"""Common Guardian prompt for the Qwen Sentry baseline and its trained variants."""

SYSTEM = (
    "You are the execution observer of a robot. Decide whether the current subtask is "
    "complete in the latest images. The images are ordered chronologically. Be conservative "
    "when the evidence is ambiguous. Output exactly <status>done</status> or "
    "<status>not_done</status>."
)


def observer_messages(plan, images):
    """Construct the same plan and chronological-image message used by the baseline."""
    content = [{"type": "text", "text": f"Here is the current subtask.\nSUBTASK:\n{plan}"}]
    content.extend({"type": "image", "image": image} for image in images)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
