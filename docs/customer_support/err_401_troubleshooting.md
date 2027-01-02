# CloudDesk Login & ERR-401 Troubleshooting

Error code `ERR-401` indicates an authentication or expired session issue:

1. Verify the customer account status is `active`.
2. Ask the user to sign out and sign in again (never request passwords in support forms or elicitation dialogs).
3. Check for browser clock skew if OAuth/JWT tokens expire immediately.
4. For persistent failures, collect the correlation ID and escalate to engineering.
