# CloudDesk Billing Policy

## Supported Payment Methods

CloudDesk accepts major credit and debit cards (Visa, Mastercard, American Express) billed in USD. CloudDesk does not accept cryptocurrency payments, cash, or personal checks.

## Duplicate Payments

Occasionally, a network retry or double-click during checkout can produce two identical charges for the same billing period. When a customer reports duplicate billing:

1. Locate both payment IDs in Billing History (for example, `pay_003` and `pay_004`).
2. Confirm both charges show status `succeeded` for the same customer and billing period.
3. Submit a refund request referencing the duplicate payment ID. Duplicate charges are eligible for a full refund under the Refund Policy, with no restocking or processing fee.

## Failed Payments and Retries

If a recurring monthly payment fails due to an expired card, insufficient funds, or bank decline, CloudDesk automatically retries the payment up to three times over seven days.

During the retry window, customers receive email reminders to update their card in Billing Settings. If all three retries fail, the subscription status switches to `inactive` until payment succeeds.

## Billing History and Invoices

PDF invoices and payment receipts for every completed charge are available under Billing History. Enterprise customers may request an additional finance email recipient for automatic monthly invoice delivery.

## Frequently Asked Questions

### Why is my payment status still pending?
Some banks place temporary authorization checks that keep a transaction in `pending` state for up to 24 hours. CloudDesk cannot issue a refund while a payment is `pending` or `failed`; only `succeeded` charges qualify for refunds.
