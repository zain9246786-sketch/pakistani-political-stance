# Annotation guidelines

Each tweet is labelled for its stance towards **each** of the three parties: PML-N, PPP and PTI.

| Label | Code | Meaning |
|---|---|---|
| Neutral | 0 | The tweet takes no position on the party, or does not concern it. |
| Favour | 1 | The tweet supports the party, its leaders, its policies or its actions. |
| Against | 2 | The tweet criticises or opposes the party, its leaders, its policies or its actions. |

Examples:

- "Great speech by Bilawal Bhutto! #JiyeBhutto" → PPP: favour
- "PMLN's economic policies are a disaster!" → PML-N: against

## Principles

- Judge the text itself, not outside knowledge.
- Annotate every party the tweet refers to.
- Attribute criticism of a policy to the party most clearly associated with it. If this is unclear, label it neutral.
- For sarcasm, label the intended (not the literal) stance.
- Mark tweets as irrelevant if they are non-English, spam, or abusive without political content. Irrelevant tweets were removed before release.

## Gold labels

The gold label for each tweet and party is the majority vote of the three annotators. When all three annotators disagree, the gold label is neutral (0).
