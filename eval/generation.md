# Generation Evaluation

## Dataset

- Total questions: 30
- Answerable questions: 25
- Unanswerable questions: 5
- Languages: {'AZ': 10, 'TR': 10, 'EN': 10}

## Generation Metrics

- Successful requests: 30
- Failed requests: 0
- Answerability accuracy: 90.00%
- Abstention rate: 26.67%
- False abstentions: 3
- False answers: 0
- Source hit rate: 88.00%
- Expected page hit rate: 88.00%

## Faithfulness Evaluation

- Selected sample: 10
- Successful judge evaluations: 10
- Judge faithful: 9
- Judge unfaithful: 1

## Manual Agreement

Manual labels are pending. Complete `manual_faithfulness.json` and run the agreement command.

## Failed Requests

No failed requests.

## Interpretation

- Answerability accuracy measures whether the system answered answerable questions and abstained on unanswerable ones.
- False abstention means the system refused an answerable question.
- False answer means the system answered an unanswerable question.
- Source hit rate checks whether the expected source was returned.
- Expected page hit rate checks whether the expected source and page were both returned.
- Faithfulness is evaluated against the retrieved context, not external knowledge.
- Manual agreement is meaningful only after independent human review.
