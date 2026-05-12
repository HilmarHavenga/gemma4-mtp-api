$uri = "http://localhost:4000/v1/chat/completions"

$headers = @{
    Authorization = "Bearer local-key"
    "Content-Type" = "application/json"
}

$bodyObject = @{
    model = "google/gemma-4-E4B-it"
    messages = @(
        @{
            role = "user"
            content = "Explain speculative decoding in one paragraph."
        }
    )
    max_tokens = 200
}

$bodyJson = $bodyObject | ConvertTo-Json -Depth 10 -Compress

$response = Invoke-RestMethod `
    -Uri $uri `
    -Method POST `
    -Headers $headers `
    -Body $bodyJson

$response | ConvertTo-Json -Depth 100