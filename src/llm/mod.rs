//! Model routing, transports and message types.

mod client;
mod router;
mod types;

pub use client::{HttpTransport, MockTransport, ModelTransport};
pub use router::{BreakerRegistry, ConfigCache, RoleRouter, RouterBuilder};
pub use types::{
    Completion, CompletionRequest, Message, Role, RoutedCompletion, TokenUsage, ToolCall, ToolSpec,
};
