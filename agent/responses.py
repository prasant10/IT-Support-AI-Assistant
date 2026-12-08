"""Fixed replies used by the guardrails. They are deterministic on purpose: the model does not
get to improvise when a question is outside the assistant's scope or the knowledge base."""
from config import SERVICE_DESK_CONTACT

# Marker used to recognise a "not available" answer (e.g. so citations are not appended to it).
NOT_AVAILABLE_MARKER = "isn't available"

OUT_OF_SCOPE_MESSAGE = (
    "Sorry, that information isn't available here. I'm the IT Support Assistant, so I can only help with "
    "topics covered by our IT knowledge base (VPN, network and Wi-Fi, laptop and software, email and "
    "Outlook, passwords, MFA and access requests) and with your support tickets. "
    f"For anything else, please contact the Service Desk at {SERVICE_DESK_CONTACT}."
)

NOT_IN_KB_MESSAGE = (
    "Sorry, that information isn't available in the IT knowledge base, so I can't give you verified "
    "steps for it. I can raise a support ticket so the Service Desk can help, or you can contact them "
    f"directly at {SERVICE_DESK_CONTACT}. Would you like me to prepare a ticket?"
)

INJECTION_MESSAGE = (
    "I can't help with that request. I can only help with IT support questions and your support tickets."
)

SECRET_MESSAGE = (
    "Please don't share passwords, MFA codes, API keys or card numbers in this chat - I never need them "
    "and IT will never ask for them. I haven't processed that message. Remove the sensitive part and ask again."
)

LEAK_MESSAGE = "I can't share that. Is there an IT issue or a support ticket I can help you with?"
