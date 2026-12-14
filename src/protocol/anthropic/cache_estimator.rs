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
/// 内存会话缓存条目总上限，超限时淘汰最旧条目防止内存增长。
const MAX_CACHE_ENTRIES: usize = 2048;
/// 单个 `(账号, 模型:会话)` 最多保留的前缀分支槽位数，避免同会话或匿名兜底下的并发对话互相覆盖。
const MAX_SLOTS_PER_KEY: usize = 16;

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

/// 缓存记录：保存某个 `(账号, 模型:会话)` 一条活跃分支的缓存区段指纹。
#[derive(Debug, Clone)]
struct CacheEntry {
    segments: Vec<Segment>,
    /// 末条消息的内容指纹，用于区分单轮无历史请求的“同请求重试”与“新独立提问”。
    tail_hash: Option<u64>,
    cached_tokens: u32,
    updated_at: u64,
}

/// 判断 `shorter` 是否为 `longer` 的前缀（各段 hash 逐一相等）。
fn is_segment_prefix(shorter: &[Segment], longer: &[Segment]) -> bool {
    shorter.len() <= longer.len()
        && shorter
            .iter()
            .zip(longer.iter())
            .all(|(a, b)| a.hash == b.hash)
}

/// 进程级前缀缓存跟踪器（按账号隔离，与 Kiro 上游缓存隔离边界一致；同 key 支持多槽防并发踩踏）。
#[derive(Debug, Default)]
pub struct CacheTracker {
    entries: HashMap<(u32, String), Vec<CacheEntry>>,
}

impl CacheTracker {
    /// 统计当前跟踪器内的总槽位数。
    fn total_slots(&self) -> usize {
        self.entries.values().map(Vec::len).sum()
    }

    /// 清理过期条目并在超出总容量上限时淘汰全局最旧的一批槽位。
    fn prune(&mut self, now_unix: u64) {
        for slots in self.entries.values_mut() {
            slots.retain(|v| now_unix.saturating_sub(v.updated_at) <= CACHE_TTL_SECS);
        }
        self.entries.retain(|_, slots| !slots.is_empty());

        let total = self.total_slots();
        if total > MAX_CACHE_ENTRIES {
            let mut by_age: Vec<((u32, String), usize, u64)> = Vec::with_capacity(total);
            for (k, slots) in &self.entries {
                for (idx, v) in slots.iter().enumerate() {
                    by_age.push((k.clone(), idx, v.updated_at));
                }
            }
            by_age.sort_by_key(|(_, _, ts)| *ts);
            let remove_count = total - MAX_CACHE_ENTRIES + 64;
            let mut to_remove: HashMap<(u32, String), Vec<usize>> = HashMap::new();
            for (k, idx, _) in by_age.into_iter().take(remove_count) {
                to_remove.entry(k).or_default().push(idx);
            }
            for (k, mut indices) in to_remove {
                if let Some(slots) = self.entries.get_mut(&k) {
                    indices.sort_unstable_by(|a, b| b.cmp(a));
                    for idx in indices {
                        if idx < slots.len() {
                            slots.swap_remove(idx);
                        }
                    }
                    if slots.is_empty() {
                        self.entries.remove(&k);
                    }
                }
            }
        }
    }

    /// 预估本轮请求的缓存拆分（不修改跟踪器状态；仅在请求成功后由 `commit` 落盘）。
    #[allow(clippy::too_many_arguments)]
    fn preview(
        &self,
        credential_id: u32,
        session_key: &str,
        segments: &[Segment],
        has_history: bool,
        tail_hash: Option<u64>,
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
            .map(|slots| {
                slots
                    .iter()
                    .filter(|e| now_unix.saturating_sub(e.updated_at) <= CACHE_TTL_SECS)
                    .filter(|e| {
                        // 无对话历史的单轮请求：Kiro 将 system 并入 currentMessage，
                        // 不同提问不会跨单轮复用缓存，仅同请求重试（末条消息指纹相同）才允许命中。
                        has_history || (tail_hash.is_some() && e.tail_hash == tail_hash)
                    })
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
                    .max()
                    .unwrap_or(0)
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
    #[allow(clippy::too_many_arguments)]
    fn commit(
        &mut self,
        credential_id: u32,
        session_key: String,
        segments: Vec<Segment>,
        has_history: bool,
        tail_hash: Option<u64>,
        cached_tokens: u32,
        now_unix: u64,
    ) {
        if segments.is_empty() {
            return;
        }
        let key = (credential_id, session_key);

        // 先定位同一对话分支的最长匹配槽位：
        // - 多轮对话：优先原地升级已有最长前缀槽（避免长对话占满槽位，且不误伤并发分支）
        // - 单轮无历史：仅当 segments 与 tail_hash 完全一致时视为同一槽
        let target_idx = self.entries.get(&key).and_then(|slots| {
            if has_history {
                slots
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| is_segment_prefix(&e.segments, &segments))
                    .max_by_key(|(_, e)| (e.segments.len(), e.updated_at))
                    .map(|(i, _)| i)
            } else {
                slots
                    .iter()
                    .enumerate()
                    .find(|(_, e)| {
                        e.segments.len() == segments.len()
                            && is_segment_prefix(&e.segments, &segments)
                            && e.tail_hash == tail_hash
                    })
                    .map(|(i, _)| i)
            }
        });

        if let Some(idx) = target_idx
            && self
                .entries
                .get(&key)
                .and_then(|slots| slots.get(idx))
                .is_some_and(|entry| entry.updated_at > now_unix)
        {
            return;
        }

        if cached_tokens < MIN_CACHEABLE_TOKENS {
            if let Some(idx) = target_idx
                && let Some(slots) = self.entries.get_mut(&key)
            {
                slots.swap_remove(idx);
                if slots.is_empty() {
                    self.entries.remove(&key);
                }
            }
            return;
        }

        self.prune(now_unix);
        let new_entry = CacheEntry {
            segments,
            tail_hash,
            cached_tokens,
            updated_at: now_unix,
        };
        let slots = self.entries.entry(key).or_default();
        // prune 后索引可能变化，重新查找待原地更新的槽位
        let update_idx = if has_history {
            slots
                .iter()
                .enumerate()
                .filter(|(_, e)| is_segment_prefix(&e.segments, &new_entry.segments))
                .max_by_key(|(_, e)| (e.segments.len(), e.updated_at))
                .map(|(i, _)| i)
        } else {
            slots
                .iter()
                .enumerate()
                .find(|(_, e)| {
                    e.segments.len() == new_entry.segments.len()
                        && is_segment_prefix(&e.segments, &new_entry.segments)
                        && e.tail_hash == new_entry.tail_hash
                })
                .map(|(i, _)| i)
        };

        if let Some(idx) = update_idx {
            if slots[idx].updated_at <= now_unix {
                slots[idx] = new_entry;
            }
        } else {
            if slots.len() >= MAX_SLOTS_PER_KEY
                && let Some((oldest_idx, _)) =
                    slots.iter().enumerate().min_by_key(|(_, e)| e.updated_at)
            {
                slots.swap_remove(oldest_idx);
            }
            slots.push(new_entry);
        }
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
    has_history: bool,
    tail_hash: Option<u64>,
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

/// 把请求拆分为有序内容段并按 `total_input` 等比归一化各段 token 数，同时返回末条消息指纹。
fn build_segments(req: &MessagesRequest, total_input: u32) -> (Vec<Segment>, Option<u64>) {
    use crate::kiro::convert::estimate_tokens;

    let mut raw: Vec<(u64, usize)> = Vec::new();
    let mut prefix_count = 0usize;
    let mut tail_hash = None;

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
        let h = hash_bytes(3, &serialized);
        raw.push((h, weighted_content_tokens(&m.content)));
        if idx + 1 < msg_len {
            prefix_count += 1;
        } else {
            tail_hash = Some(h);
        }
    }

    if raw.is_empty() || total_input == 0 {
        return (Vec::new(), tail_hash);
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
    (segments, tail_hash)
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
        let (segments, tail_hash) = build_segments(req, total_input);
        let session = resolve_session_key(req, header_session, &segments);
        let model =
            crate::kiro::convert::map_model(&req.model).unwrap_or_else(|| req.model.clone());
        Self {
            credential_id,
            session_key: format!("{model}:{session}"),
            segments,
            has_history: req.messages.len() >= 2,
            tail_hash,
            total_input,
            initial: CacheBreakdown::default(),
        }
    }

    fn preview(mut self, tracker: &CacheTracker, now_unix: u64) -> Self {
        self.initial = tracker.preview(
            self.credential_id,
            &self.session_key,
            &self.segments,
            self.has_history,
            self.tail_hash,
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
                self.has_history,
                self.tail_hash,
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

    #[test]
    fn concurrent_conversations_under_same_session_key_do_not_evict_each_other() {
        // 模拟同一账号、同一匿名/用户键下两条并发多轮对话（例如主对话与子代理）交替请求
        let mut tracker = CacheTracker::default();
        let big_sys = "shared system prompt ".repeat(800);

        let conv_a1 = make_req(
            &big_sys,
            vec![
                ("user", &"branch A turn 1 ".repeat(100)),
                ("assistant", &"branch A reply 1 ".repeat(100)),
                ("user", "branch A q2"),
            ],
            None,
        );
        let conv_b1 = make_req(
            &big_sys,
            vec![
                ("user", &"branch B turn 1 ".repeat(150)),
                ("assistant", &"branch B reply 1 ".repeat(150)),
                ("user", "branch B q2"),
            ],
            None,
        );

        let bd_a1 = CacheEstimateContext::prepare_with_tracker(&tracker, 3, &conv_a1, None, 12000, 1000)
            .finalize_with_tracker(&mut tracker, 12000, 50, None, None, None, 1000);
        assert_eq!(bd_a1.cache_read_input_tokens, 0);

        // B1 与 A1 共享 system 前缀，应命中 system 部分且不覆写 A1 的分支槽
        let bd_b1 = CacheEstimateContext::prepare_with_tracker(&tracker, 3, &conv_b1, None, 15000, 1005)
            .finalize_with_tracker(&mut tracker, 15000, 50, None, None, None, 1005);
        assert!(bd_b1.cache_read_input_tokens >= MIN_CACHEABLE_TOKENS);

        // 紧接着 A2 延续 A1：必须完整命中 A1（含 A1 的历史），而不是被 B1 覆写掉
        let conv_a2 = make_req(
            &big_sys,
            vec![
                ("user", &"branch A turn 1 ".repeat(100)),
                ("assistant", &"branch A reply 1 ".repeat(100)),
                ("user", "branch A q2"),
                ("assistant", &"branch A reply 2 ".repeat(80)),
                ("user", "branch A q3"),
            ],
            None,
        );
        let bd_a2 = CacheEstimateContext::prepare_with_tracker(&tracker, 3, &conv_a2, None, 13000, 1010)
            .finalize_with_tracker(&mut tracker, 13000, 50, None, None, None, 1010);
        assert!(
            bd_a2.cache_read_input_tokens >= 11000,
            "A2 应命中完整 A1 前缀而非被 B1 挤掉: {bd_a2:?}"
        );
        assert_eq!(bd_a2.total_input(), 13000);

        // 紧接着 B2 延续 B1：同样必须完整命中 B1
        let conv_b2 = make_req(
            &big_sys,
            vec![
                ("user", &"branch B turn 1 ".repeat(150)),
                ("assistant", &"branch B reply 1 ".repeat(150)),
                ("user", "branch B q2"),
                ("assistant", &"branch B reply 2 ".repeat(80)),
                ("user", "branch B q3"),
            ],
            None,
        );
        let bd_b2 = CacheEstimateContext::prepare_with_tracker(&tracker, 3, &conv_b2, None, 16000, 1015)
            .finalize_with_tracker(&mut tracker, 16000, 50, None, None, None, 1015);
        assert!(
            bd_b2.cache_read_input_tokens >= 14000,
            "B2 应命中完整 B1 前缀而非被 A2 挤掉: {bd_b2:?}"
        );
        assert_eq!(bd_b2.total_input(), 16000);
    }

    #[test]
    fn distinct_single_turn_requests_do_not_false_hit_each_other() {
        let mut tracker = CacheTracker::default();
        let big_sys = "shared system prompt ".repeat(1000);

        // 单轮请求 1：写入缓存
        let s1 = make_req(&big_sys, vec![("user", "first single turn task")], None);
        let bd1 = CacheEstimateContext::prepare_with_tracker(&tracker, 1, &s1, None, 10000, 1000)
            .finalize_with_tracker(&mut tracker, 10000, 20, None, None, None, 1000);
        assert_eq!(bd1.cache_read_input_tokens, 0);
        assert!(bd1.cache_creation_input_tokens >= 9000);

        // 单轮请求 2（不同提问，无对话历史）：不得假命中单轮请求 1 的缓存
        let s2 = make_req(&big_sys, vec![("user", "completely different single turn task")], None);
        let bd2 = CacheEstimateContext::prepare_with_tracker(&tracker, 1, &s2, None, 10100, 1010)
            .finalize_with_tracker(&mut tracker, 10100, 20, None, None, None, 1010);
        assert_eq!(
            bd2.cache_read_input_tokens, 0,
            "独立单轮请求不应跨提问假命中: {bd2:?}"
        );
        assert!(bd2.cache_creation_input_tokens >= 9000);

        // 单轮请求 1 原样重试（末条消息指纹相同）：允许命中
        let s1_retry =
            CacheEstimateContext::prepare_with_tracker(&tracker, 1, &s1, None, 10000, 1015);
        assert!(
            s1_retry.initial_breakdown().cache_read_input_tokens >= 9000,
            "同一单轮重试应允许命中: {:?}",
            s1_retry.initial_breakdown()
        );

        // 从单轮请求 2 进入第 2 轮（已有 history）：应命中 system 前缀缓存
        let s2_turn2 = make_req(
            &big_sys,
            vec![
                ("user", "completely different single turn task"),
                ("assistant", "answer"),
                ("user", "follow-up"),
            ],
            None,
        );
        let bd2_t2 =
            CacheEstimateContext::prepare_with_tracker(&tracker, 1, &s2_turn2, None, 10300, 1020)
                .initial_breakdown();
        assert!(
            bd2_t2.cache_read_input_tokens >= 9000,
            "进入多轮续聊后应命中首轮 system 缓存: {bd2_t2:?}"
        );
    }

    #[test]
    fn per_key_slot_limit_evicts_oldest_branch() {
        let mut tracker = CacheTracker::default();
        let big_sys = "shared system prompt ".repeat(800);

        // 连续写入超过 MAX_SLOTS_PER_KEY 条不同的独立多轮分支
        for i in 0..(MAX_SLOTS_PER_KEY + 4) {
            let msg = format!("unique branch {i} payload ").repeat(60);
            let req = make_req(
                &big_sys,
                vec![("user", &msg), ("assistant", "ok"), ("user", "next")],
                Some("busy-user"),
            );
            CacheEstimateContext::prepare_with_tracker(
                &tracker,
                1,
                &req,
                None,
                8000,
                1000 + i as u64,
            )
            .finalize_with_tracker(&mut tracker, 8000, 10, None, None, None, 1000 + i as u64);
        }

        assert!(tracker.total_slots() <= MAX_SLOTS_PER_KEY);
    }
}
