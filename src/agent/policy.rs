//! Central permission engine.
//!
//! The original enforced send permissions inside several independently written
//! closures (chat tools, MCP tools, inbound workflow). Here every capability
//! passes through one [`PolicyEngine`] at the tool boundary. Adding a new
//! caller type cannot accidentally bypass a permission check.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::{
    config::EmailAutomationSettings,
    error::{Error, Result},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    ListMailboxes,
    ListEmails,
    ReadEmail,
    SearchEmails,
    CountEmails,
    DraftEmail,
    SendNewEmail,
    SendReply,
    OrganizeMail,
    DeleteEmail,
    ManageDraft,
    ManageSkills,
}

impl Capability {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ListMailboxes => "list_mailboxes",
            Self::ListEmails => "list_emails",
            Self::ReadEmail => "get_email",
            Self::SearchEmails => "search_emails",
            Self::CountEmails => "count_emails",
            Self::DraftEmail => "draft_email",
            Self::SendNewEmail => "send_email",
            Self::SendReply => "send_reply",
            Self::OrganizeMail => "organize_mail",
            Self::DeleteEmail => "delete_email",
            Self::ManageDraft => "manage_draft",
            Self::ManageSkills => "manage_skills",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Caller {
    Chat {
        mailbox_id: String,
    },
    Mcp {
        mailbox_id: String,
        key_id: String,
        authorized_mailboxes: Vec<String>,
    },
    Inbound {
        mailbox_id: String,
    },
}

impl Caller {
    pub fn mcp(
        mailbox_id: impl Into<String>,
        key_id: impl Into<String>,
        authorized_mailboxes: impl IntoIterator<Item = String>,
    ) -> Self {
        let mailbox_id = mailbox_id.into();
        let authorized_mailboxes = authorized_mailboxes
            .into_iter()
            .map(|m| m.trim().to_ascii_lowercase())
            .filter(|m| !m.is_empty())
            .collect();
        Self::Mcp {
            mailbox_id,
            key_id: key_id.into(),
            authorized_mailboxes,
        }
    }

    pub fn mailbox_id(&self) -> &str {
        match self {
            Self::Chat { mailbox_id }
            | Self::Mcp { mailbox_id, .. }
            | Self::Inbound { mailbox_id } => mailbox_id,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Chat { .. } => "chat",
            Self::Mcp { .. } => "mcp",
            Self::Inbound { .. } => "inbound",
        }
    }
}

impl fmt::Display for Caller {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.label(), self.mailbox_id())
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct PolicyEngine;

impl PolicyEngine {
    pub fn check(
        &self,
        capability: Capability,
        caller: &Caller,
        settings: &EmailAutomationSettings,
    ) -> Result<()> {
        let allowed = match capability {
            Capability::ListEmails
            | Capability::ReadEmail
            | Capability::SearchEmails
            | Capability::CountEmails
            | Capability::DraftEmail => true,

            // Inbound automation operates strictly inside one message's scope:
            // never enumerate mailboxes, delete/move mail, edit/discard drafts,
            // or read/modify skills.
            Capability::ListMailboxes => !matches!(caller, Caller::Inbound { .. }),
            Capability::OrganizeMail | Capability::DeleteEmail | Capability::ManageDraft => {
                !matches!(caller, Caller::Inbound { .. })
            }
            // Match upstream: skills are operator chat-only, never inbound or MCP.
            Capability::ManageSkills => matches!(caller, Caller::Chat { .. }),

            Capability::SendNewEmail => match caller {
                Caller::Chat { .. } => settings.allow_chat_send_new_emails,
                Caller::Mcp { .. } => settings.allow_mcp_send_new_emails,
                // Inbound automation never originates a brand-new message.
                Caller::Inbound { .. } => false,
            },

            Capability::SendReply => match caller {
                Caller::Chat { .. } => settings.allow_chat_send_replies,
                Caller::Mcp { .. } => settings.allow_mcp_send_replies,
                Caller::Inbound { .. } => settings.auto_reply_on_incoming,
            },
        };

        if allowed {
            Ok(())
        } else {
            Err(Error::PolicyDenied {
                capability: capability.as_str().into(),
                caller: caller.to_string(),
                reason: format!("{} is disabled for {}", capability.as_str(), caller.label()),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caller(label: &str) -> Caller {
        let mailbox_id = "a@example.com".to_string();
        match label {
            "chat" => Caller::Chat { mailbox_id },
            "mcp" => Caller::Mcp {
                mailbox_id: mailbox_id.clone(),
                key_id: "key".into(),
                authorized_mailboxes: vec![mailbox_id],
            },
            _ => Caller::Inbound { mailbox_id },
        }
    }

    #[test]
    fn all_sends_are_denied_by_default() {
        let policy = PolicyEngine;
        let settings = EmailAutomationSettings::default();
        for label in ["chat", "mcp", "inbound"] {
            for cap in [Capability::SendNewEmail, Capability::SendReply] {
                assert!(policy.check(cap, &caller(label), &settings).is_err());
            }
        }
    }

    #[test]
    fn permissions_are_independent_per_caller_and_action() {
        let policy = PolicyEngine;
        let settings = EmailAutomationSettings {
            allow_chat_send_replies: true,
            allow_mcp_send_new_emails: true,
            auto_reply_on_incoming: true,
            ..Default::default()
        };
        assert!(policy
            .check(Capability::SendReply, &caller("chat"), &settings)
            .is_ok());
        assert!(policy
            .check(Capability::SendNewEmail, &caller("chat"), &settings)
            .is_err());
        assert!(policy
            .check(Capability::SendNewEmail, &caller("mcp"), &settings)
            .is_ok());
        assert!(policy
            .check(Capability::SendReply, &caller("mcp"), &settings)
            .is_err());
        assert!(policy
            .check(Capability::SendReply, &caller("inbound"), &settings)
            .is_ok());
        assert!(policy
            .check(Capability::SendNewEmail, &caller("inbound"), &settings)
            .is_err());
    }

    #[test]
    fn read_capabilities_are_always_allowed() {
        let policy = PolicyEngine;
        let settings = EmailAutomationSettings::default();
        assert!(policy
            .check(Capability::ReadEmail, &caller("mcp"), &settings)
            .is_ok());
        assert!(policy
            .check(Capability::DraftEmail, &caller("inbound"), &settings)
            .is_ok());
    }
}
