"""Errors the chat core raises; a transport turns them into messages for the user."""


class ChatError(Exception):
    """A request could not produce a complete reply."""


class ReplyTruncated(ChatError):
    """Generation stopped at the reply limit."""


class ReplyCancelled(Exception):
    """The caller no longer wants the reply."""
