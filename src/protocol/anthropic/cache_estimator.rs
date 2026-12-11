//! Kiro 上游不返回 Anthropic 风格的 Prompt Caching token 拆分字段。
//! 本模块按「凭据账号 + 会话 + 5 分钟 TTL」跟踪每轮请求的内容前缀指纹，
//! 将总输入 token 严格守恒地拆分为 `(input_tokens, cache_creation_input_tokens, cache_read_input_tokens)`，
//! 上游明确返回缓存用量时优先使用，积分无法区分缓存、普通输入及输出。

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::{Mutex, OnceLock};

use super::handler::{weighted_content_tokens, weighted_tool_tokens};
use super::types::MessagesRequest;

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
    cached_tokens: u32,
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
        total_input: u32,
        now_unix: u64,
    ) -> CacheBreakdown {
        if total_input == 0 || segments.is_empty() {
            return CacheBreakdown {
                input_tokens: total_input,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
            };
        }
        let boundary_tokens: u32 = segments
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
                for (cur, prev) in segments.iter().zip(entry.segments.iter()) {
                    if cur.hash == prev.hash {
                        matched = matched.saturating_add(cur.tokens);
                    } else {
                        break;
                    }
                }
                matched.min(entry.cached_tokens)
            })
            .unwrap_or(0);

        let (cache_read, cache_creation) = if matched_tokens >= MIN_CACHEABLE_TOKENS {
            (
                matched_tokens,
                boundary_tokens.saturating_sub(matched_tokens),
            )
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
        cached_tokens: u32,
        now_unix: u64,
    ) {
        if segments.is_empty() {
            return;
        }
        let key = (credential_id, session_key);
        if self
            .entries
            .get(&key)
            .is_some_and(|entry| entry.updated_at > now_unix)
        {
            return;
        }
        if cached_tokens < MIN_CACHEABLE_TOKENS {
            self.entries.remove(&key);
            return;
        }
        self.prune(now_unix);
        self.entries.insert(
            key,
            CacheEntry {
                segments,
                cached_tokens,
                updated_at: now_unix,
            },
        );
    }
}

// 真实读写可能覆盖全部输入，不额外增加普通输入或扩大总量。
fn normalize_breakdown(total_input: u32, cache_creation: u32, cache_read: u32) -> CacheBreakdown {
    let cache_read_input_tokens = cache_read.min(total_input);
    let cache_creation_input_tokens = cache_creation.min(total_input - cache_read_input_tokens);
    CacheBreakdown {
        input_tokens: total_input - cache_read_input_tokens - cache_creation_input_tokens,
        cache_creation_input_tokens,
        cache_read_input_tokens,
    }
}

/// 单次请求的缓存估算上下文（贯穿流式 `message_start` 到 `message_delta` 收尾）。
#[derive(Debug, Clone)]
pub struct CacheEstimateContext {
    credential_id: u32,
    session_key: String,
    segments: Vec<Segment>,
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
fn build_segments(req: &MessagesRequest, total_input: u32) -> Vec<Segment> {
    use crate::kiro::convert::estimate_tokens;

    let mut raw: Vec<(u64, usize)> = Vec::new();
    let mut prefix_count = 0usize;

    // 1) tools 定义段
    if let Some(tools) = &req.tools {
        for t in tools {
            let s = serde_json::to_string(t).unwrap_or_default();
            let tok = weighted_tool_tokens(t);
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
        // 指纹保留图片内容，计量与整轮输入共用同一权重。
        let serialized = serde_json::to_vec(m).unwrap_or_default();
        raw.push((
            hash_bytes(3, &serialized),
            weighted_content_tokens(&m.content),
        ));
        if idx + 1 < msg_len {
            prefix_count += 1;
        }
    }

    if raw.is_empty() || total_input == 0 {
        return Vec::new();
    }

    // 按累计边界取整，避免长对话把每段的舍入误差都累加到最后一条。
    let raw_sum = raw.iter().map(|(_, t)| *t).sum::<usize>().max(1) as u64;
    let mut cumulative = 0u64;
    let mut assigned = 0;
    let mut segments = Vec::with_capacity(prefix_count);
    for (hash, weight) in raw.into_iter().take(prefix_count) {
        cumulative += weight as u64;
        let end = (cumulative * u64::from(total_input) / raw_sum) as u32;
        segments.push(Segment {
            hash,
            tokens: end - assigned,
        });
        assigned = end;
    }
    segments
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
        let ctx = Self::from_request(credential_id, req, header_session, total_input);
        let tracker = global_tracker().lock().unwrap_or_else(|e| e.into_inner());
        ctx.preview(&tracker, now_unix)
    }

    pub fn prepare_with_tracker(
        tracker: &CacheTracker,
        credential_id: u32,
        req: &MessagesRequest,
        header_session: Option<&str>,
        total_input: u32,
        now_unix: u64,
    ) -> Self {
        Self::from_request(credential_id, req, header_session, total_input)
            .preview(tracker, now_unix)
    }

    fn from_request(
        credential_id: u32,
        req: &MessagesRequest,
        header_session: Option<&str>,
        total_input: u32,
    ) -> Self {
        let segments = build_segments(req, total_input);
        let session = resolve_session_key(req, header_session, &segments);
        let model =
            crate::kiro::convert::map_model(&req.model).unwrap_or_else(|| req.model.clone());
        Self {
            credential_id,
            session_key: format!("{model}:{session}"),
            segments,
            total_input,
            initial: CacheBreakdown::default(),
        }
    }

    fn preview(mut self, tracker: &CacheTracker, now_unix: u64) -> Self {
        self.initial = tracker.preview(
            self.credential_id,
            &self.session_key,
            &self.segments,
            self.total_input,
            now_unix,
        );
        self
    }

    /// 初始拆分结果（流式 `message_start` 阶段发送）。
    pub fn initial_breakdown(&self) -> CacheBreakdown {
        self.initial
    }

    /// 成功完成后按上游实际计量定稿，再记录本次缓存前缀。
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
        _output_tokens: u32,
        upstream_cache_read: Option<i32>,
        upstream_cache_creation: Option<i32>,
        _credits_used: Option<f64>,
        now_unix: u64,
    ) -> CacheBreakdown {
        let read = upstream_cache_read.and_then(|v| u32::try_from(v).ok());
        let write = upstream_cache_creation.and_then(|v| u32::try_from(v).ok());
        let bd = if read.is_some() || write.is_some() {
            normalize_breakdown(actual_total_input, write.unwrap_or(0), read.unwrap_or(0))
        } else if actual_total_input == self.total_input {
            self.initial
        } else {
            let scale = |tokens: u32| {
                (u64::from(tokens) * u64::from(actual_total_input)
                    / u64::from(self.total_input.max(1))) as u32
            };
            normalize_breakdown(
                actual_total_input,
                scale(self.initial.cache_creation_input_tokens),
                scale(self.initial.cache_read_input_tokens),
            )
        };

        if read.is_some() || write.is_some() || bd.total_input() > bd.input_tokens {
            tracker.commit(
                self.credential_id,
                self.session_key,
                self.segments,
                bd.cache_read_input_tokens + bd.cache_creation_input_tokens,
                now_unix,
            );
        }
        bd
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::anthropic::types::{ContentIn, InMsg, RequestMetadata, SystemPrompt};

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
    fn tool_images_keep_their_weight_and_content_identity_across_turns() {
        use crate::protocol::anthropic::handler::estimate_request_input_tokens_weighted as estimate;
        let mut tracker = CacheTracker::default();
        let request = |data: &str| -> MessagesRequest {
            serde_json::from_value(serde_json::json!({
                "model": "claude-opus-5-5",
                "system": "stable ".repeat(1200),
                "messages": [
                    {"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":[
                        {"type":"image","source":{"type":"base64","media_type":"image/png","data":data}},
                        {"type":"text","text":"caption"}
                    ]}]},
                    {"role":"assistant","content":"done"},
                    {"role":"user","content":"next".repeat(40)}
                ]
            })).unwrap()
        };
        let original = request(&"A".repeat(1_312_000));
        let changed = request(&"B".repeat(1_312_000));
        let total = estimate(&original);
        let prepare = |tracker: &CacheTracker, req: &MessagesRequest, now| {
            CacheEstimateContext::prepare_with_tracker(tracker, 1, req, Some("img"), total, now)
        };
        let first = prepare(&tracker, &original, 1000).finalize_with_tracker(
            &mut tracker,
            total,
            100,
            None,
            None,
            None,
            1000,
        );
        assert_eq!(first.input_tokens, 40);
        let same = prepare(&tracker, &original, 1001).initial_breakdown();
        assert_eq!(
            same.cache_read_input_tokens,
            first.cache_creation_input_tokens
        );
        assert_eq!(same.cache_creation_input_tokens, 0);
        let different = prepare(&tracker, &changed, 1002).initial_breakdown();
        let system =
            crate::kiro::convert::estimate_tokens(&original.system.as_ref().unwrap().text()) as u32;
        assert_eq!(different.cache_read_input_tokens, system);
        assert_eq!(different.cache_creation_input_tokens, total - system - 40);
        assert_eq!(different.total_input(), total);
    }

    #[test]
    fn a_model_change_does_not_reuse_another_models_prefix() {
        let mut tracker = CacheTracker::default();
        let mut req = make_req(&"stable".repeat(2000), vec![("user", "q")], Some("models"));
        CacheEstimateContext::prepare_with_tracker(&tracker, 1, &req, None, 3001, 1000)
            .finalize_with_tracker(&mut tracker, 3001, 2, None, None, None, 1000);
        req.model = "claude-opus-5-5".into();
        let other = CacheEstimateContext::prepare_with_tracker(&tracker, 1, &req, None, 3001, 1001);
        assert_eq!(other.initial_breakdown().cache_read_input_tokens, 0);
    }

    #[test]
    fn authoritative_cache_counts_include_zero_and_never_expand_the_total() {
        let req = make_req(&"stable".repeat(2000), vec![("user", "q")], Some("metered"));
        let mut tracker = CacheTracker::default();
        for (read, write, expected) in [
            (0, 0, (3000, 0, 0)),
            (3000, 0, (0, 3000, 0)),
            (2500, 900, (0, 2500, 500)),
        ] {
            let ctx =
                CacheEstimateContext::prepare_with_tracker(&tracker, 1, &req, None, 3001, 1000);
            let bd = ctx.finalize_with_tracker(
                &mut tracker,
                3000,
                1,
                Some(read),
                Some(write),
                None,
                1000,
            );
            assert_eq!(
                (
                    bd.input_tokens,
                    bd.cache_read_input_tokens,
                    bd.cache_creation_input_tokens
                ),
                expected
            );
            assert_eq!(bd.total_input(), 3000);
        }
    }

    #[test]
    fn subsequent_reads_never_exceed_the_last_confirmed_cache_size() {
        let req = make_req(&"stable".repeat(2000), vec![("user", "q")], Some("size"));
        let mut tracker = CacheTracker::default();
        let prepare = |tracker: &CacheTracker, now| {
            CacheEstimateContext::prepare_with_tracker(tracker, 1, &req, None, 3001, now)
        };
        prepare(&tracker, 1000).finalize_with_tracker(
            &mut tracker,
            3001,
            2,
            Some(0),
            Some(1500),
            None,
            1000,
        );
        let next = prepare(&tracker, 1010);
        assert_eq!(next.initial_breakdown().cache_read_input_tokens, 1500);
        next.finalize_with_tracker(&mut tracker, 3001, 2, Some(0), Some(0), None, 1010);
        assert_eq!(
            prepare(&tracker, 1020)
                .initial_breakdown()
                .cache_read_input_tokens,
            0
        );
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
        assert!(
            bd2.cache_read_input_tokens >= 3000,
            "应命中首轮 system 缓存: {bd2:?}"
        );
        assert!(
            bd2.cache_creation_input_tokens > 0,
            "新增历史应计为缓存写: {bd2:?}"
        );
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
        let req2 = make_req(
            &big_sys,
            vec![("user", "q1"), ("assistant", "a1"), ("user", "q2")],
            Some("sess-b"),
        );
        let ctx_other =
            CacheEstimateContext::prepare_with_tracker(&tracker, 2, &req2, None, 4500, 1020);
        assert_eq!(ctx_other.initial_breakdown().cache_read_input_tokens, 0);
        assert!(ctx_other.initial_breakdown().cache_creation_input_tokens >= 3000);

        // 同账号 1 但超过 5 分钟 TTL → 必须 miss
        let ctx_expired =
            CacheEstimateContext::prepare_with_tracker(&tracker, 1, &req2, None, 4500, 1400);
        assert_eq!(ctx_expired.initial_breakdown().cache_read_input_tokens, 0);
        assert!(ctx_expired.initial_breakdown().cache_creation_input_tokens >= 3000);
    }

    #[test]
    fn credits_alone_do_not_turn_a_matching_prefix_into_a_write() {
        let mut tracker = CacheTracker::default();
        let big_sys = "system prompt ".repeat(2000);
        let req1 = make_req(&big_sys, vec![("user", "q1")], Some("sess-c"));
        let ctx1 =
            CacheEstimateContext::prepare_with_tracker(&tracker, 1, &req1, None, 20000, 1000);
        ctx1.finalize_with_tracker(&mut tracker, 20000, 50, None, None, Some(0.30), 1000);

        let req2 = make_req(
            &big_sys,
            vec![("user", "q1"), ("assistant", "a1"), ("user", "q2")],
            Some("sess-c"),
        );
        let ctx2 =
            CacheEstimateContext::prepare_with_tracker(&tracker, 1, &req2, None, 21000, 1030);
        assert!(ctx2.initial_breakdown().cache_read_input_tokens >= 15000);
        let preview = ctx2.initial_breakdown();
        let bd2 = ctx2.finalize_with_tracker(&mut tracker, 21000, 50, None, None, Some(0.50), 1030);
        assert_eq!(bd2, preview);
        assert_eq!(bd2.total_input(), 21000);
    }
}
