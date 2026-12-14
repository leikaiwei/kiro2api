//! 模型定价与单次请求估算成本(USD)。
//!
//! 口径:Anthropic 公开定价(200K context 标准档),按模型名前缀分档。estimated_cost 为
//! **USD 等值基线**——无论上游是否发 meteringEvent(真实 credits),每条用量都能给出一个
//! 可汇总的美元度量,填充 `UsageRecord.estimated_cost` 与日报/汇总的 `total_cost`。
//!
//! 注意:上游 meteringEvent 只回报 credits,不含 token 计量,故 USD 全为估算值
//! (`output_tokens` = 响应字符数/4;`input_tokens` 见 [`estimate_input_tokens`],
//! 故 estimated_cost 目前只反映 output 侧、且为估算值(input 侧待后续能取到真实 input 后补齐)。
//! 定价表本身与真实 token 数一一对应,先把字段接通,精度随 token 计量改进而提升。

/// 模型定价(每百万 tokens,美元)。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelPricing {
    /// 输入每百万 tokens 成本。
    pub input_per_mtok: f64,
    /// 输出每百万 tokens 成本。
    pub output_per_mtok: f64,
}

/// 按模型名(小写、前缀/包含匹配)取定价。
pub fn get_model_pricing(model: &str) -> ModelPricing {
    let m = model.to_lowercase();
    if m.contains("opus") {
        // Opus 4.5+:$5 / $25。
        ModelPricing {
            input_per_mtok: 5.0,
            output_per_mtok: 25.0,
        }
    } else if m.contains("haiku") {
        // Haiku 4.5:$1 / $5。
        ModelPricing {
            input_per_mtok: 1.0,
            output_per_mtok: 5.0,
        }
    } else {
        // Sonnet 4.x / Sonnet 5 默认:$3 / $15。
        ModelPricing {
            input_per_mtok: 3.0,
            output_per_mtok: 15.0,
        }
    }
}

/// 单次请求的估算 USD 成本 = input×单价 + output×单价(均按每百万 tokens)。
/// 由请求内容估算输入 token:全部文本字符数 / 4,与响应侧的输出估算同一口径。
///
/// 上游的 meteringEvent 只回报 credits,不含 token 计量,故 USD 只能是估算值。此前输入项
/// **硬编码为 0**,等于把成本里通常更大的那一半整个抹掉 —— 长上下文对话尤甚,USD 上限
/// 因此系统性偏松。估算不精确,但比恒等于 0 接近真相得多。
/// 图片等非文本块不计入(字符数无意义),故这仍是下界。
pub fn estimate_input_tokens(system: Option<&str>, texts: &[String]) -> i32 {
    let chars: usize = system.map(|s| s.chars().count()).unwrap_or(0)
        + texts.iter().map(|t| t.chars().count()).sum::<usize>();
    (chars / 4) as i32
}

/// Anthropic 公开缓存计费倍率：缓存读 0.1x，5 分钟缓存写 1.25x。
const CACHE_READ_RATE: f64 = 0.1;
const CACHE_CREATION_RATE: f64 = 1.25;

pub fn calculate_cost(model: &str, input_tokens: i32, output_tokens: i32) -> f64 {
    calculate_cost_with_cache(model, input_tokens, output_tokens, 0, 0)
}

/// 含 Prompt Caching 拆分的单次请求估算 USD 成本。
///
/// `total_input_tokens` 为总输入 token（与 `UsageRecord.input_tokens` 口径一致），
/// 先从中扣除 `cache_read_tokens` 与 `cache_creation_tokens`（严格钳制不越界），
/// 剩余未缓存输入按原价、缓存读按 0.1x、缓存写按 1.25x 计入。
pub fn calculate_cost_with_cache(
    model: &str,
    total_input_tokens: i32,
    output_tokens: i32,
    cache_read_tokens: i32,
    cache_creation_tokens: i32,
) -> f64 {
    let pricing = get_model_pricing(model);
    let total_in = total_input_tokens.max(0);
    let cache_read = cache_read_tokens.max(0).min(total_in);
    let cache_creation = cache_creation_tokens.max(0).min(total_in - cache_read);
    let uncached_in = total_in - cache_read - cache_creation;

    let effective_input_tokens = (uncached_in as f64)
        + (cache_read as f64) * CACHE_READ_RATE
        + (cache_creation as f64) * CACHE_CREATION_RATE;
    let input_cost = effective_input_tokens * pricing.input_per_mtok / 1_000_000.0;
    let output_cost = (output_tokens.max(0) as f64) * pricing.output_per_mtok / 1_000_000.0;
    input_cost + output_cost
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opus_haiku_sonnet_tiers() {
        assert_eq!(
            get_model_pricing("claude-opus-4.6"),
            ModelPricing {
                input_per_mtok: 5.0,
                output_per_mtok: 25.0
            }
        );
        assert_eq!(
            get_model_pricing("claude-haiku-4.5"),
            ModelPricing {
                input_per_mtok: 1.0,
                output_per_mtok: 5.0
            }
        );
        assert_eq!(
            get_model_pricing("claude-sonnet-4.5"),
            ModelPricing {
                input_per_mtok: 3.0,
                output_per_mtok: 15.0
            }
        );
        // 未知 → 默认 sonnet 档
        assert_eq!(
            get_model_pricing("something-else"),
            ModelPricing {
                input_per_mtok: 3.0,
                output_per_mtok: 15.0
            }
        );
        // 大小写不敏感
        assert_eq!(
            get_model_pricing("CLAUDE-OPUS-4.8"),
            ModelPricing {
                input_per_mtok: 5.0,
                output_per_mtok: 25.0
            }
        );
    }

    #[test]
    fn cost_is_input_plus_output() {
        // sonnet: 1M input @ $3 + 1M output @ $15 = $18
        let c = calculate_cost("claude-sonnet-4.5", 1_000_000, 1_000_000);
        assert!((c - 18.0).abs() < 1e-9, "got {c}");
        // opus output-only(本中转当前 input=0 的典型场景):40000 output @ $25/M = $1.0
        let out_only = calculate_cost("claude-opus-4.6", 0, 40_000);
        assert!((out_only - 1.0).abs() < 1e-9, "got {out_only}");
    }

    #[test]
    fn zero_tokens_is_zero_cost() {
        assert_eq!(calculate_cost("claude-sonnet-4.5", 0, 0), 0.0);
    }

    #[test]
    fn negative_tokens_clamped_to_zero() {
        assert_eq!(calculate_cost("claude-sonnet-4.5", -5, -5), 0.0);
    }

    #[test]
    fn cache_cost_applies_read_discount_and_creation_surcharge() {
        // Opus ($5/M in, $25/M out):
        // 总输入 1_000_000 = 800_000 cache_read (0.1x) + 100_000 cache_creation (1.25x) + 100_000 uncached (1.0x)
        // 等效输入 = 80_000 + 125_000 + 100_000 = 305_000 → $1.525；输出 40_000 → $1.0；合计 $2.525
        let c = calculate_cost_with_cache("claude-opus-5-5", 1_000_000, 40_000, 800_000, 100_000);
        assert!((c - 2.525).abs() < 1e-9, "got {c}");

        // 缓存字段越界时严格钳制在 total_input 内，不出现负未缓存输入
        let clamped = calculate_cost_with_cache("claude-opus-5-5", 100_000, 0, 200_000, 50_000);
        assert!((clamped - 0.05).abs() < 1e-9, "got {clamped}");
    }
}
