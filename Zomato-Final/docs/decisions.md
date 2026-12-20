# Engineering decisions

| Decision                     | Context                                                  | Choice                                                             | Consequence                                                                               |
|:-----------------------------|:---------------------------------------------------------|:-------------------------------------------------------------------|:------------------------------------------------------------------------------------------|
| Repeated restaurant IDs      | A restaurant may be new at prediction time.              | Freeze training counts in each saved pipeline.                     | An unseen restaurant receives count zero. Other missing attributes use training defaults. |
| Limited evidence at checkout | Actual cooking time and refunds arrive later.            | Use the historical preparation average and exclude outcome fields. | Current delays can remain hidden until dispatch.                                          |
| Unequal error costs          | A missed cancellation costs eight false flags.           | Choose the cutoff on training out-of-fold probabilities.           | More completed orders receive optional checks.                                            |
| Short policy documents       | Splitting can separate a restriction from its exception. | Index one document with its ID per chunk.                          | Wrong retrieval can still return an irrelevant full sentence.                             |

## Risk register

| Risk              | Signal                    | Owner         | Response                                                  |
|:------------------|:--------------------------|:--------------|:----------------------------------------------------------|
| Data drift        | Sustained PSI above 0.2   | Data owner    | Check source changes and rerun validation.                |
| Excessive calls   | Selection ratio below 0.8 | Operations    | Review false alarms before changing contact rules.        |
| Irrelevant policy | Wrong support citation    | Support lead  | Escalate disputed answers and expand evaluation examples. |
| Sensitive text    | Raw payload in logs       | Service owner | Restrict log fields and remove affected exports.          |
