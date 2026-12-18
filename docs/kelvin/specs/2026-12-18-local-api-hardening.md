# Local API hardening after the pre-Phase 4 security review

Status: Built (awaiting merge) · Approved by Kelvin ("i approve", 2026-12-18) · Scope: balanced · `fix/local-api-hardening` · before Phase 4

## For Kelvin's approval (plain language)

The December 18 review found that any program on this PC can read every saved chat through the running app, that the app has no limit on connections, and that a new chats folder on Windows is open to every account. Kelvin approved the three fixes. Settings outside the code (Ollama address, folder permissions) were changed separately and are recorded in [decisions](../decisions.md).

- **Session key** · Each launch makes a secret key. The launcher opens the page with the key in the address, after the `#`, which the browser never sends. The page keeps it for that tab and sends it with every chat request. Requests without it get "403 Forbidden". Refreshing the tab keeps working. A tab left open across a server restart shows "Open CsoulGPT again from its window" because the key changed. Recommended over a fixed key stored on disk (survives restarts, but another file to protect) and over a cookie (cookies on `127.0.0.1` are shared with every other local server).
- **Browser chats only** · The page's list and open requests return only browser chats. Terminal chats stay available through `python -B main.py chats`.
- **Limits** · A connection that sends nothing for 30 seconds is closed. At most two replies stream at once; a third tab gets "CsoulGPT is already answering in two other tabs. Wait for one to finish, then try again."
- **Private new folder** · On Windows, a chats folder the app creates is limited to the current user, SYSTEM and Administrators. Existing folders and files are not changed. If Windows refuses, the app warns once and keeps saving.
- **Page policy** · Add `base-uri 'none'` and `form-action 'none'` to the page's security policy.
- **Cost and risk** · About a day. Scripts that start the server (`input_battery.py`, `evaluate_chat.py`) must read the key. Existing chats, replies and speed are unchanged.

**Done when**

1. As Kelvin, I launch CsoulGPT, chat, refresh, reopen saved browser chats and keep chatting as before. No saved file changes from reading.
2. As another program on this PC without the key, every `/api` request gets 403 and reveals nothing: no list, no chat, no reply, no delete.
3. A terminal chat cannot be listed or opened through the browser API.
4. An idle connection closes after about 30 seconds; a third simultaneous reply is refused with the message above while two others stream.
5. A chats folder created on Windows has no entry for Users, Authenticated Users or Everyone.
6. Full Python and Node suites pass; `evaluate_chat.py` gives the same 17 of 18 checks as `main`; `input_battery.py` still reaches the server.

## Standards applied

OWASP ASVS 5.0 V4 (access control), V3 (session management: unpredictable session keys, constant-time compare), V13 (API), OWASP Top 10 A01 and A05, Microsoft guidance on NTFS ACL inheritance, Local chat data integrity (saved-chat spec). Existing Host and Origin checks stay.

## Agent section (technical)

`browser_chat.serve` makes `secrets.token_urlsafe(32)` per launch, stores it on the server args, and prints and opens `http://127.0.0.1:<port>/#key=<token>`. All `/api/*` routes (GET, POST, DELETE) require header `X-CsoulGPT-Key` compared with `hmac.compare_digest`; missing or wrong → 403 before any file read, lookup or model call. Static assets stay public; they hold no secrets. Check order: Host, Origin (POST/DELETE), key. The page reads `location.hash`, keeps the key in `sessionStorage` (per origin and tab), removes the hash with `history.replaceState`, and sends the header on every `fetch` to `/api`. On 403 it shows the reopen message and disables sending. Never log the key beyond the launch line; never put it in a query string.

`get_chats`: list returns only `source == "browser"` chats (skipped counts unchanged rules); detail returns 404 for any non-browser chat.

`ChatHandler.timeout = 30` (socket inactivity). POST `/api/chat` takes a non-blocking slot from a server-wide `BoundedSemaphore(2)`; on refusal it sends one error event with the busy message and no model call; release in `finally`.

`chat_store.locked`: on Windows, create the chats folder itself (parents as today) with `CreateDirectoryW` and a security descriptor from SDDL `D:P(A;OICI;FA;;;OW)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)` via ctypes; an existing folder is left alone (ERROR_ALREADY_EXISTS is fine). On any other failure fall back to the current `mkdir` and warn once on stderr.

CSP becomes `default-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'`.

`input_battery.py` and `evaluate_chat.py` read the key from the launch line (or their in-process args) and send the header.

Tests: 403 for every `/api` route without or with a wrong key (no file read, no model call), constant-time compare used, terminal chat 404 and absent from the list, idle timeout, third concurrent POST refused while two hold, Windows ACL on a new folder (skipped off Windows), CSP header, existing Host/Origin tests unchanged, Node tests for key extraction and hash removal. Rendered browser smoke: launch, chat, refresh, reopen, restart message.

## Slices

| # | Slice and file owners | Done check | Status | Commit |
|---|---|---|---|---|
| 1 | A · `browser_chat.py`, `chat_store.py`, `input_battery.py`, `evaluate_chat.py`, `test_chat_store.py`, `test_local_chat.py`, `test_input_battery.py`, `test_evaluate_chat.py`, `test_lookup.py`. B · `web/chat.js`, `web/markdown.test.js`, `README.md`, `docs/usage.md`. Lead · this spec, `docs/kelvin/decisions.md` | Done-when 1–6 | done | 9cff2c8, 94fa344, c7b9d2f, 3551ad4, fa42567 |

## Revisions

2026-12-18 · Written from the approved review recommendations.
2026-12-18 · Advisor (go with changes), all taken: one helper sets up the key and reply slots for `serve()` and `evaluate_chat.py`'s in-process server; malformed, duplicate, non-ASCII or missing keys are refused before the compare and the key is never empty; DELETE also refuses non-browser chats, checked under the folder lock; the reply slot is taken after the key check and before `read_request` (compaction and lookup happen there) and released in `finally` on every path; the page uses one authenticated fetch helper for every `/api` call (including the recovery fetch), scrubs the `#` at once, copes with blocked `sessionStorage`, and keeps a persistent "reopen" state that no later render clears, also when an old tab gets connection refused after a restart on a new port; `input_battery.py` reads the key with a bounded wait; the Windows folder is created in one step with a protected access list (owner, SYSTEM, Administrators) through `CreateDirectoryW` with an SDDL descriptor, so there is no window and no external program; existing folders and non-Windows systems are unchanged. Also update `test_lookup.py` and the Phase 3 test that expected terminal chats in the list. Known limit: the launch address is a bearer key and can appear in browser history or a console capture; a program running as Kelvin's own account is outside this protection.
2026-12-18 · Audit round 1 (fix first: a refused connection expired the page; malformed keys reached the compare; a refused delete removed leftovers) and round 2 (reopen hint on list and detail errors; exact key length) fixed. Accepted as is: no overall connection cap beyond the 30 s idle close; folder-wide leftover cleanup when deleting a missing chat (unchanged from `main`); `E:\CsoulGPT` stays writable for Codex agents.
