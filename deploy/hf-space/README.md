---
title: Verdikt API
emoji: 📝
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: server.py
pinned: false
license: apache-2.0
short_description: Summarizes many customer reviews into one verdict
---

# Verdikt API

The summarizer behind [Verdikt](https://github.com/userbooi/ReviewSummarizer). It runs [userboiboi/verdikt-primera](https://huggingface.co/userboiboi/verdikt-primera), a PRIMERA model fine-tuned to summarize customer reviews, on ZeroGPU.

It has one endpoint, `/summarize`. It takes `texts`, a list of 1–45 reviews of at most 5,000 characters each, and returns `{"review_count": ..., "summary": "..."}`. Try it on this page, or call it with Gradio's client:

```js
import { Client } from "@gradio/client";

const client = await Client.connect("<user>/<space-name>");
const result = await client.predict("/summarize", { texts: ["Great coffee.", "Slow service."] });
console.log(result.data[0].summary);
```

ZeroGPU attaches a GPU only while a summary is generated, a few seconds each. Hugging Face gives every visitor a daily GPU allowance (2 minutes without logging in), so each visitor can make a few dozen summaries a day. After a period without visits the Space sleeps, and the first request then waits while it starts and loads the model.
