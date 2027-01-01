# CloudDesk Account and Security Policy

## Password Reset

Customers who forget their password can reset it using the Forgot Password link on the login page. CloudDesk emails a single-use reset link valid for 30 minutes. For security reasons, support agents never see or send plaintext passwords.

## Account Recovery Without Email Access

If you can no longer access your registered email address, submit an identity verification request through the support portal. Once ownership is verified, our security team updates the primary email address and triggers a fresh password reset.

## Changing Your Primary Email Address

Account owners may update their primary email under Profile Settings. The change takes effect only after confirming the verification link sent to the new address.

## Permanent Account Deletion

Permanent account deletion removes all workspace data, tickets, and logs after a 14-day grace period. Deletion requests can be canceled during those 14 days by signing in and selecting Restore Workspace. After day 14, deletion is irreversible.

## Two-Factor Authentication (2FA)

CloudDesk strongly recommends enabling two-factor authentication under Security Settings using any standard TOTP authenticator app. Backup recovery codes should be stored offline in a secure password manager.

## Unauthorized Access Response

If someone has accessed your account without permission:

1. Change your password immediately.
2. Revoke all active browser and API sessions under Security Settings.
3. Rotate any API keys stored in integrations.
4. Open a `critical` priority security ticket so our team can review access logs.

## API Key Best Practices

Store API keys exclusively in environment variables (such as `.env` files listed in `.gitignore`). Never hardcode keys in source files, expose them in client-side code, or commit them to Git repositories.
