//! Agent: context assembly, tools, permissions, skills and the run loop.

mod context;
mod policy;
mod runner;
mod skills;
mod tools;

pub use context::build_chat_context;
pub use policy::{Caller, Capability, PolicyEngine};
pub use runner::{
    AgentEvent, AgentEventKind, AgentOutcome, AgentRequest, AgentRunner, AgentServices, StopReason,
    ToolOutcome,
};
pub use skills::{
    append_skill_prompt, enabled_skills, find_resource, find_skill, load_skills, try_load_skills,
    upsert_skill, SkillInput, SKILLS_SETTING_KEY,
};
pub use tools::{
    EmailTool, MailTransport, OutgoingMail, RecordingMailer, Tool, ToolContext, ToolKind,
    ToolRegistry,
};
