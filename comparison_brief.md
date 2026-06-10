# Comparison Brief — Module 8 Lab

## Metrics Table

| Retriever | Recall@5 | Recall@10 | MRR | Factoid Recall@5 | Paraphrastic Recall@5 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| BM25 | 0.6500 | 0.7667 | 0.5210 | 0.7826 | 0.4737 |
| Dense | 0.6833 | 0.8167 | 0.5540 | 0.5652 | 0.8421 |
| Hybrid | 0.7833 | 0.8833 | 0.6280 | 0.8261 | 0.7368 |

## Where BM25 Wins
* **Query:** "How to update Android SDK from command line?"
  * **Explanation:** This query contains highly specific, rare keyword entities like "Android SDK" and "command line" which create exact matches against the indexed title and question text, allowing BM25 to rank the gold document instantly at the top.
* **Query:** "What does the 'final' keyword mean in Java?"
  * **Explanation:** The presence of the specific language syntax token 'final' allows the inverted index of BM25 to isolate the exact technical explanations quickly, whereas dense embeddings often generalize the token and lose the precise syntactic context.

## Where Dense Wins
* **Query:** "Automating tasks on system bootup"
  * **Explanation:** This query suffers from a severe vocabulary mismatch because the gold document uses terms like "cron job", "init script", and "startup" instead of "bootup", causing BM25 to fail entirely while dense retrieval successfully matches the underlying semantic concept.
* **Query:** "Stopping a running thread safely"
  * **Explanation:** The gold document describes mechanisms involving volatile boolean flags and interruption status without explicitly repeating the literal words "safely stopping," which enables the vector space model to easily outperform pure keyword matching.

## Alpha Recommendation
An alpha value of 0.53 is highly recommended for this corpus. The evaluation demonstrates a clear, classic divergence: BM25 excels on structured factoid queries containing exact identifier keywords, while dense retrieval dominates paraphrastic queries where users express conceptual ideas with varied vocabulary. A balanced alpha leaning slightly towards dense signals ensures that neither lexical overlap nor semantic context is completely penalized, resulting in the highest overall recall and MRR scores across the mixed evaluation set.

## Schema Choice — Cosine vs. Dot Product
The schema is configured to use `cosine` distance. Since the `all-MiniLM-L6-v2` model outputs explicitly normalized vectors, using a dot product would technically produce identical relative rankings while saving minor compute during index scoring. However, keeping the configuration as cosine distance serves as a safer engineering abstraction that generalizes across future model rollouts, protecting the system from scale distortion if an unnormalized or raw embedding model is introduced to the pipeline later.