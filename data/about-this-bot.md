# About the Docs Chatbot

This is a sample knowledge-base file. Replace it with your own documents.

## How it works

The Docs Chatbot answers questions using files placed in the `data/` folder and files
uploaded through the web interface. Documents are split into chunks of about 1,000
characters. When a user asks a question, the bot ranks chunks with the BM25 keyword
algorithm, sends the top four to the DeepSeek `deepseek-chat` model, and cites the
source files in its answer.

## Supported file types

PDF, Word (.docx), plain text, Markdown, CSV and JSON files are supported.

## Refund policy (example content)

Customers can request a full refund within 14 days of purchase. After 14 days, refunds
are given as store credit for up to 60 days. Refund requests are sent to the billing
team and are processed within 5 business days.

## Support hours (example content)

The support team is available Monday to Friday, 9:00 to 18:00 Pakistan Standard Time.
Urgent issues outside those hours can be raised through the on-call channel.
