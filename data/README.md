# Data Format

Place evaluation files in this directory as UTF-8 `.jsonl` (one JSON object per line):

```json
{
  "id": "example_0001",
  "question": "who voices hiro in big hero 6",
  "answers": ["Ryan Potter"],
  "passages": [
    {"title": "Big Hero 6 (film)", "text": "Hiro Hamada is voiced by Ryan Potter..."},
    {"title": "Big Hero 6 (TV series)", "text": "..."}
  ]
}
```

`passages` may also be a list of plain strings when document titles are omitted.
