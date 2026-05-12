# Gemma 4 (MTP) Local API

OpenAI-compatible FastAPI server for running Gemma 4 locally with MTP support, including text, image and audio inputs


## Requirements

* NVIDIA GPU (CUDA capable)
* Docker
* NVIDIA Container Toolkit (GPU support in Docker)
* Hugging Face account + access to Gemma models

## Project Structure

.
├── src/        # API + server code
│   ├── app.py
│   └── chatbot.cs
├── tests/      # PowerShell test scripts
│   ├── test_audio.ps1
│   ├── test_image.ps1
│   └── test_text.ps1
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── README.md
└── .gitignore


## Setup

Set your Hugging Face token in the docker compose file:

## Build & Run

Build manually:
docker build -t gemma4-with-mtp .
docker compose up -d

Or build with Docker Compose:
docker compose up -d --build

## First Run

* Downloads ~30GB of model data
* Cached in Docker volume (hf-cache)
* Subsequent runs are fast

## API

Base URL:
[http://localhost:4000](http://localhost:4000)

Endpoint:
POST /v1/chat/completions

API Key:
Authorization: Bearer local-key

## Test Scripts

.\tests\test-gemma-text.ps1
.\tests\test-gemma-image.ps1
.\tests\test-gemma-audio.ps1

## Run Console Chat App

dotnet run src/chatbot.cs

## Rebuild After Changes

docker compose up -d --build

## Health Check

curl [http://localhost:4000/v1/models](http://localhost:4000/v1/models)

## Notes

* Runs locally
* Uses Hugging Face Transformers
* OpenAI-compatible API
