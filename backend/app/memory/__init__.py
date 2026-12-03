"""Conversation memory: ONE ongoing conversation per user and facility, so follow-ups ("what about her?", "who is his
care manager?") know who or what they mean, and the chat page shows the same conversation every time.

How a message flows (steps of the design, "Thread Memory Architecture"):
  00 auth          the API has already identified the caller (snf_mcp get_caller)          api/routes.py
  01 owner         HMAC(Cognito sub) + facility → the caller's one conversation             owner.py, store.py
  02 reserve       the turn is recorded once per request_id (idempotent retries)           store.py
  03 lease         a fenced lock on the conversation for this turn                         store.py
  04-08 resolve    back-reference? → look back (20 turns / 24 h) → revalidate → bind/ask    references.py
  09 pipeline      the existing question pipeline answers (app/engine)                     conversation.py
  10 prepare       the encrypted turn: question, answer, mentions, disclosures              mentions.py, crypto.py
  11 commit        fenced commit, then finalize                                            store.py

Modules:
  conversation.py  ConversationMemory: runs the steps above around QueryService; history for the chat page
  store.py         MongoDB storage: conversations + turns, indexes (unique owner, TTL), the lease/commit protocol
  references.py    back-reference detection and the look-back binding (never by gender; one fit or ask)
  mentions.py      who and what an answered turn was about, and which capabilities its answer needed
  history.py       re-checks stored answers against the caller's CURRENT access before showing them again
  crypto.py        AES-256-GCM for turn payloads, bound to their conversation and turn
  keys.py          per-conversation data keys, wrapped by AWS KMS (production) or a local key (development, tests)
  owner.py         the owner key: HMAC-SHA256(secret, Cognito sub) + facility
  models.py        the data shapes stored and exchanged
  sweeper.py       background recovery of turns interrupted mid-way
  errors.py        MemoryUnavailable, ConversationBusy, RequestReused

What never happens: the model never sees past messages or real names; the browser stores nothing; a stored answer is
never shown without re-checking access; a back-reference is never guessed (several fits or none → the user is asked).
"""
