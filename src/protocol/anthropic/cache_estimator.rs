//! Kiro 上游不返回 Anthropic 风格的 Prompt Caching token 拆分字段。
//! 本模块按「凭据账号 + 会话 + 5 分钟 TTL」跟踪每轮请求的内容前缀指纹，
//! 将总输入 token 严格守恒地拆分为 `(input_tokens, cache_creation_input_tokens, cache_read_input_tokens)`，
//! 并结合上游真实返回的 `credits_used` 做冷启动纠偏。

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::{Mutex, OnceLock};

use super::types::{ContentIn, MessagesRequest};

/// Anthropic Prompt Caching 的最小可缓存前缀门槛（token）。
pub const MIN_CACHEABLE_TOKENS: u32 = 1024;
/// 缓存前缀默认有效窗口（5 分钟，与 Anthropic ephemeral prompt cache 对齐）。
pub const CACHE_TTL_SECS: u64 = 300;
/// 内存会话缓存条目上限，超限时淘汰最旧条目防止内存增长。
const MAX_CACHE_ENTRIES: usize = 2048;

/// 标准 Anthropic 输入侧三项 token 拆分（严格满足三者之和等于总输入 token）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheBreakdown {
    pub input_tokens: u32,
    pub cache_creation_input_tokens: u32,
    pub cache_read_input_tokens: u32,
}

impl CacheBreakdown {
    /// 总输入 token 校验值。
    pub fn total_input(&self) -> u32 {
        self.input_tokens
            .saturating_add(self.cache_creation_input_tokens)
            .saturating_add(self.cache_read_input_tokens)
    }
}

/// 单个内容段的稳定指纹与估算 token 数。
#[derive(Debug, Clone, PartialEq, Eq)]
struct Segment {
    hash: u64,
    tokens: u32,
}

/// 缓存记录：保存某个 `(账号, 会话)` 最近一次成功请求的缓存区段指纹。
#[derive(Debug, Clone)]
struct CacheEntry {
    segments: Vec<Segment>,
    updated_at: u64,
}

/// 进程级前缀缓存跟踪器（按账号隔离，与 Kiro 上游缓存隔离边界一致）。
#[derive(Debug, Default)]
pub struct CacheTracker {
    entries: HashMap<(u32, String), CacheEntry>,
}

impl CacheTracker {
    /// 清理过期条目并在超出容量上限时淘汰最旧的一批。
    fn prune(&mut self, now_unix: u64) {
        self.entries
            .retain(|_, v| now_unix.saturating_sub(v.updated_at) <= CACHE_TTL_SECS);
        if self.entries.len() > MAX_CACHE_ENTRIES {
            let mut by_age: Vec<((u32, String), u64)> = self
                .entries
                .iter()
                .map(|(k, v)| (k.clone(), v.updated_at))
                .collect();
            by_age.sort_by_key(|(_, ts)| *ts);
            let remove_count = self.entries.len() - MAX_CACHE_ENTRIES + 64;
            for (k, _) in by_age.into_iter().take(remove_count) {
                self.entries.remove(&k);
            }
        }
    }

    /// 预估本轮请求的缓存拆分（不修改跟踪器状态；仅在请求成功后由 `commit` 落盘）。
    fn preview(
        &self,
        credential_id: u32,
        session_key: &str,
        segments: &[Segment],
        boundary_end: usize,
        total_input: u32,
        now_unix: u64,
    ) -> CacheBreakdown {
        if total_input == 0 || boundary_end == 0 {
            return CacheBreakdown {
                input_tokens: total_input,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
            };
        }
        let boundary_tokens: u32 = segments[..boundary_end]
            .iter()
            .fold(0u32, |acc, s| acc.saturating_add(s.tokens));
        if boundary_tokens < MIN_CACHEABLE_TOKENS {
            return CacheBreakdown {
                input_tokens: total_input,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
            };
        }

        let matched_tokens = self
            .entries
            .get(&(credential_id, session_key.to_string()))
            .filter(|e| now_unix.saturating_sub(e.updated_at) <= CACHE_TTL_SECS)
            .map(|entry| {
                let mut matched = 0u32;
                for (cur, prev) in segments[..boundary_end].iter().zip(entry.segments.iter()) {
                    if cur.hash == prev.hash {
                        matched = matched.saturating_add(cur.tokens);
                    } else {
                        break;
                    }
                }
                matched
            })
            .unwrap_or(0);

        let (cache_read, cache_creation) = if matched_tokens >= MIN_CACHEABLE_TOKENS {
            (matched_tokens, boundary_tokens.saturating_sub(matched_tokens))
        } else {
            (0, boundary_tokens)
        };
        normalize_breakdown(total_input, cache_creation, cache_read)
    }

    /// 请求成功后记录当前缓存区段指纹，供同账号后续轮次命中。
    fn commit(
        &mut self,
        credential_id: u32,
        session_key: String,
        segments: Vec<Segment>,
        now_unix: u64,
    ) {
        if segments.is_empty() {
            return;
        }
        self.prune(now_unix);
        self.entries.insert(
            (credential_id, session_key),
            CacheEntry {
                segments,
                updated_at: now_unix,
            },
        );
    }
}

/// 保证三项之和严格等于 `total_input`，且当 `total_input > 0` 时至少保留 `input_tokens >= 1`。
fn normalize_breakdown(total_input: u32, mut cache_creation: u32, mut cache_read: u32) -> CacheBreakdown {
    if total_input == 0 {
        return CacheBreakdown::default();
    }
    let cached_sum = cache_creation.saturating_add(cache_read);
    let max_cached = total_input.saturating_sub(1);
    if cached_sum > max_cached {
        let mut excess = cached_sum - max_cached;
        let cut_creation = cache_creation.min(excess);
        cache_creation -= cut_creation;
        excess -= cut_creation;
        let cut_read = cache_read.min(excess);
        cache_read -= cut_read;
    }
    let input_tokens = total_input
        .saturating_sub(cache_creation)
        .saturating_sub(cache_read);
    CacheBreakdown {
        input_tokens,
        cache_creation_input_tokens: cache_creation,
        cache_read_input_tokens: cache_read,
    }
}

/// 根据模型名给出“输入未命中缓存时每 1000 input token 的保守冷启动积分下限”。
/// 参考线上真实观测：Sonnet 5.5 命中缓存 ~0.003-0.006 cr/1k in，冷启动 ~0.013+ cr/1k in；
/// Opus 5.5 命中缓存 ~0.007-0.022 cr/1k in，冷启动明显偏高。仅用于明显冷启动时的防呆纠偏。
fn cold_start_credits_per_1k_input(model: &str) -> f64 {
    let m = model.to_ascii_lowercase();
    if m.contains("haiku") {
        0.008
    } else if m.contains("opus") {
        0.040
    } else {
        0.012
    }
}

/// 估算输出 token 占用的积分份额，避免短输入长输出被误判为输入未命中缓存。
fn estimated_output_credits(model: &str, output_tokens: u32) -> f64 {
    let per_1k = {
        let m = model.to_ascii_lowercase();
        if m.contains("haiku") {
            0.030
        } else if m.contains("opus") {
            0.250
        } else {
            0.120
        }
    };
    (output_tokens as f64 / 1000.0) * per_1k
}

/// 单次请求的缓存估算上下文（贯穿流式 `message_start` 到 `message_delta` 收尾）。
#[derive(Debug, Clone)]
pub struct CacheEstimateContext {
    credential_id: u32,
    session_key: String,
    model: String,
    segments: Vec<Segment>,
    boundary_end: usize,
    total_input: u32,
    initial: CacheBreakdown,
}

fn global_tracker() -> &'static Mutex<CacheTracker> {
    static TRACKER: OnceLock<Mutex<CacheTracker>> = OnceLock::new();
    TRACKER.get_or_init(|| Mutex::new(CacheTracker::default()))
}

fn hash_bytes(tag: u8, bytes: &[u8]) -> u64 {
    let mut h = DefaultHasher::new();
    tag.hash(&mut h);
    bytes.hash(&mut h);
    h.finish()
}

/// 把请求拆分为有序内容段并按 `total_input` 等比归一化各段 token 数。
fn build_segments(req: &MessagesRequest, total_input: u32) -> (Vec<Segment>, usize) {
    use crate::kiro::convert::estimate_tokens;

    let mut raw: Vec<(u64, usize)> = Vec::new();
    let mut prefix_count = 0usize;

    // 1) tools 定义段
    if let Some(tools) = &req.tools {
        for t in tools {
            let s = serde_json::to_string(t).unwrap_or_default();
            let tok = estimate_tokens(&s).max(1);
            raw.push((hash_bytes(1, s.as_bytes()), tok));
            prefix_count += 1;
        }
    }

    // 2) system 提示词段
    if let Some(sys) = &req.system {
        let text = sys.text();
        if !text.is_empty() {
            let tok = estimate_tokens(&text).max(1);
            raw.push((hash_bytes(2, text.as_bytes()), tok));
            prefix_count += 1;
        }
    }

    // 3) messages 对话历史段（最后一条之前的历史也纳入缓存前缀区）
    let msg_len = req.messages.len();
    for (idx, m) in req.messages.iter().enumerate() {
        let serialized = serde_json::to_string(m).unwrap_or_default();
        let tok = match &m.content {
            ContentIn::Text(s) => estimate_tokens(s),
            ContentIn::Blocks(_) => estimate_tokens(&serialized),
        }
        .max(1);
        raw.push((hash_bytes(3, serialized.as_bytes()), tok));
        if idx + 1 < msg_len {
            prefix_count += 1;
        }
    }

    if raw.is_empty() || total_input == 0 {
        return (Vec::new(), 0);
    }

    // 按比例缩放到 total_input，消除舍入误差保证 sum == total_input
    let raw_sum: usize = raw.iter().map(|(_, t)| *t).sum::<usize>().max(1);
    let mut segments: Vec<Segment> = Vec::with_capacity(raw.len());
    let mut assigned = 0u32;
    for (i, (h, rtok)) in raw.iter().enumerate() {
        let scaled = if i + 1 == raw.len() {
            total_input.saturating_sub(assigned)
        } else {
            let v = ((*rtok as u64) * (total_input as u64) / (raw_sum as u64)) as u32;
            v.min(total_input.saturating_sub(assigned))
        };
        assigned = assigned.saturating_add(scaled);
        segments.push(Segment {
            hash: *h,
            tokens: scaled,
        });
    }

    (segments, prefix_count)
}

/// 解析请求级会话标识：优先 `x-kiro-session`，其次 `metadata.user_id`，最后用首段指纹兜底。
fn resolve_session_key(
    req: &MessagesRequest,
    header_session: Option<&str>,
    segments: &[Segment],
) -> String {
    if let Some(s) = header_session.map(str::trim).filter(|s| !s.is_empty()) {
        return format!("hdr:{s}");
    }
    if let Some(uid) = req
        .metadata
        .as_ref()
        .and_then(|m| m.user_id.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return format!("uid:{uid}");
    }
    let seed = segments.first().map(|s| s.hash).unwrap_or(0);
    format!("anon:{seed:016x}")
}

impl CacheEstimateContext {
    /// 构造本次请求的初始缓存估算（用于流式 `message_start` 或非流式预估）。
    pub fn prepare(
        credential_id: u32,
        req: &MessagesRequest,
        header_session: Option<&str>,
        total_input: u32,
        now_unix: u64,
    ) -> Self {
        let mut tracker = global_tracker().lock().unwrap_or_else(|e| e.into_inner());
        tracker.prune(now_unix);
        Self::prepare_with_tracker(&tracker, credential_id, req, header_session, total_input, now_unix)
    }

    /// 使用指定跟踪器做初始估算（便于单元测试完全隔离）。
    pub fn prepare_with_tracker(
        tracker: &CacheTracker,
        credential_id: u32,
        req: &MessagesRequest,
        header_session: Option<&str>,
        total_input: u32,
        now_unix: u64,
    ) -> Self {
        let (segments, boundary_end) = build_segments(req, total_input);
        let session_key = resolve_session_key(req, header_session, &segments);
        let initial = tracker.preview(
            credential_id,
            &session_key,
            &segments,
            boundary_end,
            total_input,
            now_unix,
        );
        Self {
            credential_id,
            session_key,
            model: req.model.clone(),
            segments,
            boundary_end,
            total_input,
            initial,
        }
    }

    /// 初始拆分结果（流式 `message_start` 阶段发送）。
    pub fn initial_breakdown(&self) -> CacheBreakdown {
        self.initial
    }

    /// 请求成功完成时定稿：写入跟踪器，并结合上游真实 metering/credits 做最终修正。
    pub fn finalize(
        self,
        actual_total_input: u32,
        output_tokens: u32,
        upstream_cache_read: Option<i32>,
        upstream_cache_creation: Option<i32>,
        credits_used: Option<f64>,
        now_unix: u64,
    ) -> CacheBreakdown {
        let mut tracker = global_tracker().lock().unwrap_or_else(|e| e.into_inner());
        self.finalize_with_tracker(
            &mut tracker,
            actual_total_input,
            output_tokens,
            upstream_cache_read,
            upstream_cache_creation,
            credits_used,
            now_unix,
        )
    }

    /// 使用指定跟踪器定稿（便于单元测试）。
    #[allow(clippy::too_many_arguments)]
    pub fn finalize_with_tracker(
        self,
        tracker: &mut CacheTracker,
        actual_total_input: u32,
        output_tokens: u32,
        upstream_cache_read: Option<i32>,
        upstream_cache_creation: Option<i32>,
        credits_used: Option<f64>,
        now_unix: u64,
    ) -> CacheBreakdown {
        // 先记录本轮缓存区段，供后续轮次命中
        if self.boundary_end > 0 && self.total_input >= MIN_CACHEABLE_TOKENS {
            tracker.commit(
                self.credential_id,
                self.session_key.clone(),
                self.segments[..self.boundary_end].to_vec(),
                now_unix,
            );
        }

        // 若上游自己返回了精确缓存字段，优先采纳上游口径
        let up_read = upstream_cache_read.and_then(|v| u32::try_from(v).ok()).unwrap_or(0);
        let up_create = upstream_cache_creation.and_then(|v| u32::try_from(v).ok()).unwrap_or(0);
        if up_read > 0 || up_create > 0 {
            return normalize_breakdown(actual_total_input.max(up_read + up_create), up_create, up_read);
        }

        // 若实际总输入与初始估算不同，按比例缩放初始缓存拆分保持守恒
        let mut bd = if actual_total_input == self.total_input {
            self.initial
        } else if self.total_input == 0 {
            CacheBreakdown {
                input_tokens: actual_total_input,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
            }
        } else {
            let ratio_read = ((self.initial.cache_read_input_tokens as u64)
                * (actual_total_input as u64)
                / (self.total_input as u64)) as u32;
            let ratio_create = ((self.initial.cache_creation_input_tokens as u64)
                * (actual_total_input as u64)
                / (self.total_input as u64)) as u32;
            normalize_breakdown(actual_total_input, ratio_create, ratio_read)
        };

        // 结合上游真实 credits_used 做冷启动纠偏：
        // 若预判为大段缓存读（>= 8192），但扣除输出估算后的单位输入积分仍高于冷启动门槛，
        // 说明上游实际未命中缓存（如缓存淘汰），将缓存读修正为缓存写。
        if bd.cache_read_input_tokens >= 8192
            && let Some(credits) = credits_used
            && credits.is_finite()
            && credits > 0.0
        {
            let input_credits = (credits - estimated_output_credits(&self.model, output_tokens)).max(0.0);
            let cr_per_1k = input_credits / (actual_total_input.max(1) as f64 / 1000.0);
            if cr_per_1k >= cold_start_credits_per_1k_input(&self.model) {
                bd = normalize_breakdown(
                    actual_total_input,
                    bd.cache_creation_input_tokens.saturating_add(bd.cache_read_input_tokens),
                    0,
                );
            }
        }

        bd
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::anthropic::types::{InMsg, RequestMetadata, SystemPrompt};

    fn make_req(sys: &str, msgs: Vec<(&str, &str)>, uid: Option<&str>) -> MessagesRequest {
        MessagesRequest {
            model: "claude-sonnet-5-5".to_string(),
            system: Some(SystemPrompt::Text(sys.to_string())),
            messages: msgs
                .into_iter()
                .map(|(role, text)| InMsg {
                    role: role.to_string(),
                    content: ContentIn::Text(text.to_string()),
                })
                .collect(),
            max_tokens: Some(1024),
            stream: Some(true),
            tools: None,
            tool_choice: None,
            metadata: uid.map(|u| RequestMetadata {
                user_id: Some(u.to_string()),
            }),
            thinking: None,
        }
    }

    #[test]
    fn short_request_below_threshold_is_not_cached() {
        let tracker = CacheTracker::default();
        let req = make_req("short system", vec![("user", "hello")], Some("s1"));
        let ctx = CacheEstimateContext::prepare_with_tracker(&tracker, 1, &req, None, 200, 1000);
        let bd = ctx.initial_breakdown();
        assert_eq!(bd.input_tokens, 200);
        assert_eq!(bd.cache_creation_input_tokens, 0);
        assert_eq!(bd.cache_read_input_tokens, 0);
        assert_eq!(bd.total_input(), 200);
    }

    #[test]
    fn multi_turn_same_account_hits_cache_and_conserves_total_input() {
        let mut tracker = CacheTracker::default();
        let big_sys = "system prompt ".repeat(600);

        // 第 1 轮：system 写入缓存，user 算未缓存输入
        let req1 = make_req(&big_sys, vec![("user", "question 1")], Some("sess-a"));
        let ctx1 = CacheEstimateContext::prepare_with_tracker(&tracker, 1, &req1, None, 4000, 1000);
        let bd1 = ctx1.finalize_with_tracker(&mut tracker, 4000, 100, None, None, Some(0.06), 1000);
        assert_eq!(bd1.total_input(), 4000);
        assert_eq!(bd1.cache_read_input_tokens, 0);
        assert!(bd1.cache_creation_input_tokens >= 3500);
        assert!(bd1.input_tokens >= 1);

        // 第 2 轮（同账号、60s 内）：system 命中缓存读，第 1 轮问答写入缓存，第 2 轮提问为输入
        let req2 = make_req(
            &big_sys,
            vec![
                ("user", "question 1"),
                ("assistant", &"answer 1 ".repeat(120)),
                ("user", "question 2"),
            ],
            Some("sess-a"),
        );
        let ctx2 = CacheEstimateContext::prepare_with_tracker(&tracker, 1, &req2, None, 5500, 1060);
        let bd2 = ctx2.finalize_with_tracker(&mut tracker, 5500, 80, None, None, Some(0.02), 1060);
        assert_eq!(bd2.total_input(), 5500);
        assert!(bd2.cache_read_input_tokens >= 3000, "应命中首轮 system 缓存: {bd2:?}");
        assert!(bd2.cache_creation_input_tokens > 0, "新增历史应计为缓存写: {bd2:?}");
        assert!(bd2.input_tokens >= 1);
    }

    #[test]
    fn switching_account_or_expiring_ttl_misses_cache() {
        let mut tracker = CacheTracker::default();
        let big_sys = "system prompt ".repeat(600);
        let req1 = make_req(&big_sys, vec![("user", "q1")], Some("sess-b"));
        let ctx1 = CacheEstimateContext::prepare_with_tracker(&tracker, 1, &req1, None, 4000, 1000);
        ctx1.finalize_with_tracker(&mut tracker, 4000, 50, None, None, Some(0.05), 1000);

        // 切到账号 2 → 必须 miss
        let req2 = make_req(&big_sys, vec![("user", "q1"), ("assistant", "a1"), ("user", "q2")], Some("sess-b"));
        let ctx_other = CacheEstimateContext::prepare_with_tracker(&tracker, 2, &req2, None, 4500, 1020);
        assert_eq!(ctx_other.initial_breakdown().cache_read_input_tokens, 0);
        assert!(ctx_other.initial_breakdown().cache_creation_input_tokens >= 3000);

        // 同账号 1 但超过 5 分钟 TTL → 必须 miss
        let ctx_expired = CacheEstimateContext::prepare_with_tracker(&tracker, 1, &req2, None, 4500, 1400);
        assert_eq!(ctx_expired.initial_breakdown().cache_read_input_tokens, 0);
        assert!(ctx_expired.initial_breakdown().cache_creation_input_tokens >= 3000);
    }

    #[test]
    fn high_cold_start_credits_demotes_cache_read_to_cache_creation() {
        let mut tracker = CacheTracker::default();
        let big_sys = "system prompt ".repeat(2000);
        let req1 = make_req(&big_sys, vec![("user", "q1")], Some("sess-c"));
        let ctx1 = CacheEstimateContext::prepare_with_tracker(&tracker, 1, &req1, None, 20000, 1000);
        ctx1.finalize_with_tracker(&mut tracker, 20000, 50, None, None, Some(0.30), 1000);

        // 第 2 轮前缀看似命中，但上游收了极高冷启动积分（0.50 cr / 20k in = 0.025 cr/1k >= 0.012）
        let req2 = make_req(&big_sys, vec![("user", "q1"), ("assistant", "a1"), ("user", "q2")], Some("sess-c"));
        let ctx2 = CacheEstimateContext::prepare_with_tracker(&tracker, 1, &req2, None, 21000, 1030);
        assert!(ctx2.initial_breakdown().cache_read_input_tokens >= 15000);
        let bd2 = ctx2.finalize_with_tracker(&mut tracker, 21000, 50, None, None, Some(0.50), 1030);
        assert_eq!(bd2.cache_read_input_tokens, 0, "高冷启动积分应将缓存读纠偏为缓存写");
        assert!(bd2.cache_creation_input_tokens >= 15000);
        assert_eq!(bd2.total_input(), 21000);
    }
}
