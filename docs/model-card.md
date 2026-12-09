# Model card: toxicity classifier

Card version 1.0, written on 7 December 2026.

This card describes the model that is trained with the settings in `params.yaml`. Its test results are in
`metrics.json`, and the MLflow run that produced it is named in `models/run_id.txt`. The API always shows which
version it is serving at `/health`.

## 1. Model details

The model was built by team mlops-marmeladas. It reads a comment and decides whether that comment is toxic or not.

It is a simple and well-known kind of text model. First, TF-IDF turns each comment into a list of word weights. A
word gets a high weight when it appears in this comment but is rare in other comments. Then logistic regression
learns how much each word pushes a comment towards toxic, and gives a probability between 0 and 1. The model only
looks at single words, and it keeps the 21,396 most frequent ones.

A comment counts as toxic when its probability is 0.76 or higher. We chose this cut-off on the validation data,
because it gave the best F1 score. The cut-off is saved inside the model, so the API and the evaluation always
use the same one.

The settings were chosen with an Optuna search. The model is stored in MLflow and takes up 22.5 MiB. Training uses
fixed random seeds and a fixed version of the data. Our
`reproduce.py` script has confirmed this. The code is under the GPL-3.0 licence, and the data is under CC0.

## 2. Intended use

The model aims to help moderators of a news site. It gives every new comment a score, so moderators can read the most
likely comments to be toxic first. The model only puts the comments in order. A person always decides what gets removed.

The model should not be used to remove or hide comments without a person checking them. It should not be used to
judge people or accounts, only single comments. It was trained on English news comments, so it should not be used
for other languages or for other kinds of text, such as chats, product reviews, or legal and medical writing.

## 3. Factors

Some things can change how well the model works.

The biggest one is identity words. Harmless comments that mention an identity, such as "gay", "muslim" or "black",
are flagged more often than other harmless comments. This happens because these words often appear in toxic comments
in the training data.

Length is also important. Long comments are harder for the model, because it counts words but does not understand word
order or context.

Spelling is another potential issue. Someone who writes "stup1d" instead of "stupid" can hide a word the model knows.

The data comes from one comment platform used by English-language news sites in the late 2010s, and the way
people write changes over time, so the model may slowly get worse.

## 4. Metrics

Only about 8% of comments are toxic. This means accuracy is not a useful number on its own. We use three other numbers instead.

The first is F1 for the toxic class. It balances two things. Recall is how many toxic comments we catch. Precision is
how many of the flagged comments are really toxic. The model must reach an F1 of at least 0.60.

The second is ROC AUC. It shows how well the model ranks toxic comments above harmless ones. This matters because the
moderators' queue is ordered by that ranking. The model must reach at least 0.93.

The third is our fairness number. It is the share of harmless comments that mention an identity but are still
flagged as toxic. It must stay at 0.35 or below.

These limits are written in `params.yaml`. A model that misses any of them is stopped in CI, and `promote.py` will not
put it into production.

## 5. Evaluation data

We tested the model on the test part of the `google/civil_comments` dataset from Hugging Face. It has 96,862
comments, and 8.0% of them are toxic. The model never saw these comments during training. We also did not use them to
choose the cut-off or the settings. We checked that no comment appears in both the test data and the training data.

The cut-off and the settings were chosen on a separate validation part with 96,255 comments.

## 6. Training data

The training data comes from the same dataset. Each comment was rated by several people. We call a comment toxic
when at least half of them said it was toxic.

Before training, we remove extra spaces, empty comments and repeated comments. Then we take a sample of 500,000
comments that keeps the same 8% share of toxic ones. A set of automatic checks in `src/contract.py` makes sure the
data looks right before training starts. For example, it checks that the labels are only 0 or 1, and that no comment
is in two parts of the data at once.

The comments are public and do not include any names of authors or user IDs.

## 7. Results

These are the results on the test data, taken from `metrics.json`.

| What we measured                                         | Result |
| -------------------------------------------------------- | ------ |
| F1 for toxic comments                                    | 0.637  |
| Precision                                                | 0.613  |
| Recall                                                   | 0.662  |
| ROC AUC                                                  | 0.941  |
| PR AUC                                                   | 0.692  |
| Accuracy                                                 | 0.940  |
| Harmless comments wrongly flagged, all                   | 0.036  |
| Harmless comments wrongly flagged, with an identity word | 0.180  |
| F1 for comments under 200 characters                     | 0.674  |
| F1 for longer comments                                   | 0.600  |

In plain words, the model catches about two out of three toxic comments. About three out of five comments it flags
are really toxic.

The most important result is the fairness gap. A harmless comment that mentions an identity is about five times more
likely to be flagged than a harmless comment in general. The identity group in the test data has 3,876 harmless
comments: the ones whose text has one of 10 identity words or its plural.

A few examples we tested on the running service show the same picture. "You are a stupid idiot." gets a score of
1.00. "You are a stup1d id1ot." gets 0.71 and is not flagged. "I am a gay man and I liked this article." gets 0.95
and is flagged, even though it is friendly.

The service is fast. On our local cluster, 95% of requests were answered within 2.8 ms, and one client could send
about 430 requests per second.

## 8. Ethical considerations

Fairness is the main concern. Because of the identity gap, comments by or about minorities would reach moderators
more often. The quality gate puts a limit on this gap, and a person makes every final decision. Still, this is the
first thing we would improve before real use, for example by adding more training examples that mention identities.

People stay in control. The model never removes anything by itself. A new model version is only used after a named
person approves it with `promote.py`. The name and time of the approval are saved with the version.

Privacy is protected. A comment can mention a real person, so we treat comment text as personal data. The service
does not store or log any comment text. It only keeps counts, lengths and probabilities. Tests check that no
comment text ends up in the metrics, the logs or the saved drift reports.

The model can be tricked. People can get past it with creative spelling. It should never be presented as a guarantee
that all toxic comments are found.

## 9. Limitations and recommendations

The model reads single words and ignores context. It misses sarcasm, and it can flag a comment that only quotes an
insult. One such pair of comments is kept as a test that is expected to fail (`test_disguised_insult_and_thanks` in
`tests/test_model_quality.py`).

We cannot measure accuracy live, because the service does not get the correct answers back. Instead, we watch the
share of comments that the model flags. If it moves far from normal, the alert `ToxicityPredictionShift` fires. We
also check for drift with an Evidently report in `src/drift.py`.

When drift is found, `src/heal.py` can retrain the model on the data in `data/raw`. The new version must pass the quality gate, and a person
must approve it. If a new version turns out to be worse, we can switch back to the previous one in under two minutes.
The steps are in `docs/runbook.md`.

This card should be checked again whenever the type of model, the data or the quality limits change.

## 10. Risks and the EU AI Act

| Risk                                                        | How serious | What we do about it                                                                |
| ----------------------------------------------------------- | ----------- | ---------------------------------------------------------------------------------- |
| Harmless comments with identity words get flagged too often | Medium      | A limit in the quality gate, and a person decides                                  |
| Toxic comments are missed because of spelling or context    | Medium      | Moderators still read the queue, and an alert watches the flagged share            |
| Comment text leaks                                          | Medium      | No text is stored or logged, and a test checks this                                |
| A bad model goes into production                            | High        | The quality gate in CI and in `promote.py`, a named approval, and a quick rollback |
| The model gets worse as language changes                    | Medium      | A drift report, an alert, and retraining with approval                             |

The team's belief is that this system is not high-risk under the EU AI Act. Ordering a moderation queue is not one of
the uses listed in Annex III, and a person makes every decision to remove a comment. The rules for chatbots and
generated content do not apply either, because the system does not talk to anyone or create any content. That is why
we see it as a minimal-risk system.

For minimal-risk systems, the Act mainly asks that the people who use them understand them well enough. This is
called AI literacy, and it is in Article 4. We still keep this card, the human approval and the monitoring as good
practice.

This reading would change if the model started removing comments by itself, or if its scores were used to judge
people instead of comments. A website using the model would also need to tell its users that automated tools help
with moderation, under the EU Digital Services Act.
