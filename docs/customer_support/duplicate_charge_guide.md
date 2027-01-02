# CloudDesk Duplicate Charge Troubleshooting

If a customer sees two identical charges for the same billing period:

1. Retrieve payment history for the authenticated customer.
2. Confirm both payments have status `succeeded` (or `completed`) and share the same `billing_period`.
3. Check whether a pending or approved refund already exists.
4. Cross-reference `policy://refunds` for eligibility and standard processing timelines (5-7 business days).
5. Escalate any refund write action for human approval; automated tools are read-only.
