//! 基础设施层：收件箱，存放模型运行期间用户发出的内容；交互层写入，编排层与主循环按顺序取走。

use serde::Deserialize;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// 模型运行期间按回车后的发送方式
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SendMode {
    /// 立刻发出：模型在当前任务中下一次被调用时就能看到
    #[default]
    Now,
    /// 排队：当前任务全部结束后，再作为新的一轮处理
    Queue,
}

impl SendMode {
    pub const ALL: [Self; 2] = [Self::Now, Self::Queue];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Now => "now",
            Self::Queue => "queue",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Now => "立刻发出",
            Self::Queue => "排队",
        }
    }

    pub fn summary(self) -> &'static str {
        match self {
            Self::Now => "模型下一次回来就能看到",
            Self::Queue => "当前任务结束后再处理",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|mode| s.trim().eq_ignore_ascii_case(mode.as_str()))
    }
}

/// 一条尚未处理的内容
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pending {
    /// 用户键入的原文
    pub text: String,
    /// 可在当前任务中直接送达模型的提示词；`None` 表示须等当前任务结束
    pub prompt: Option<String>,
}

/// 可克隆的收件箱句柄
#[derive(Clone, Default)]
pub struct Inbox(Arc<Mutex<VecDeque<Pending>>>);

impl Inbox {
    pub fn push(&self, text: String, prompt: Option<String>) {
        self.lock().push_back(Pending { text, prompt });
    }

    /// 取出当前可送达的内容；遇到须等待的条目即停，保证先发的先处理
    pub fn take_ready(&self) -> Vec<Pending> {
        let mut items = self.lock();
        let ready = items.iter().take_while(|item| item.prompt.is_some()).count();
        items.drain(..ready).collect()
    }

    /// 放回已取走、但没能得到答复的内容，仍排在最前面
    pub fn put_back(&self, taken: Vec<Pending>) {
        let mut items = self.lock();
        for item in taken.into_iter().rev() {
            items.push_front(item);
        }
    }

    pub fn has_ready(&self) -> bool {
        self.lock().front().is_some_and(|item| item.prompt.is_some())
    }

    pub fn pop_front(&self) -> Option<String> {
        self.lock().pop_front().map(|item| item.text)
    }

    /// 撤回最近一条
    pub fn pop_back(&self) -> Option<String> {
        self.lock().pop_back().map(|item| item.text)
    }

    pub fn drain(&self) -> Vec<String> {
        self.lock().drain(..).map(|item| item.text).collect()
    }

    pub fn snapshot(&self) -> Vec<Pending> {
        self.lock().iter().cloned().collect()
    }

    fn lock(&self) -> MutexGuard<'_, VecDeque<Pending>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ready_items_never_overtake_an_earlier_waiting_one() {
        let inbox = Inbox::default();
        inbox.push("先看测试".into(), Some("先看测试".into()));
        inbox.push("/clear".into(), None);
        inbox.push("新任务".into(), Some("新任务".into()));

        assert!(inbox.has_ready());
        let ready = inbox.take_ready();
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].text, "先看测试");
        assert!(!inbox.has_ready());
        assert!(inbox.take_ready().is_empty());

        assert_eq!(inbox.pop_front().as_deref(), Some("/clear"));
        assert!(inbox.has_ready());
        assert_eq!(inbox.pop_back().as_deref(), Some("新任务"));
        assert!(inbox.drain().is_empty());
    }

    #[test]
    fn send_mode_defaults_to_now_and_round_trips() {
        assert_eq!(SendMode::default(), SendMode::Now);
        for mode in SendMode::ALL {
            assert_eq!(SendMode::parse(mode.as_str()), Some(mode));
        }
        assert_eq!(SendMode::parse("later"), None);
    }
}
