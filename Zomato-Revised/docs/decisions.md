# Engineering decisions

| Decision                     | Context                                                         | Choice                                                             | Consequence                                                                               |
|:-----------------------------|:----------------------------------------------------------------|:-------------------------------------------------------------------|:------------------------------------------------------------------------------------------|
| Restaurant history           | A new restaurant may have no previous orders.                   | Store the training counts with each model.                         | An unseen restaurant receives count zero. Other missing attributes use training defaults. |
| Limited evidence at checkout | Actual cooking time and refunds arrive later.                   | Use the historical preparation average and exclude outcome fields. | Current delays can remain hidden until dispatch.                                          |
| Unequal error costs          | A missed cancellation costs as much as eight unnecessary calls. | Choose the cutoff on training out-of-fold probabilities.           | Some customers will be contacted even though they intended to complete the order.         |
| Short policy documents       | Splitting can separate a restriction from its exception.        | Index one document with its ID per chunk.                          | Customers see the full condition, even if search chose the wrong policy.                  |

## Risk register

| Risk              | Signal                    | Owner         | Response                                                  |
|:------------------|:--------------------------|:--------------|:----------------------------------------------------------|
| Data drift        | Sustained PSI above 0.2   | Data owner    | Check source changes and rerun validation.                |
| Excessive calls   | Selection ratio below 0.8 | Operations    | Review false alarms before changing contact rules.        |
| Irrelevant policy | Wrong support citation    | Support lead  | Escalate disputed answers and expand evaluation examples. |
| Sensitive text    | Raw payload in logs       | Service owner | Restrict log fields and remove affected exports.          |
