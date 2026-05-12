$uri = "http://localhost:4000/v1/chat/completions"

$headers = @{
    Authorization = "Bearer local-key"
    "Content-Type" = "application/json"
}

$audioBytes = [System.IO.File]::ReadAllBytes("./test.wav")
$audioBase64 = [Convert]::ToBase64String($audioBytes)

$bodyObject = @{
    model = "google/gemma-4-E4B-it"
    messages = @(
        @{
            role = "user"
            content = @(
                @{
                    type = "text"
                    text = "Transcribe or describe this audio."
                },
                @{
                    type = "input_audio"
                    input_audio = @{
                        data = $audioBase64
                    }
                }
            )
        }
    )
    max_tokens = 200
}

$bodyJson = $bodyObject | ConvertTo-Json -Depth 20 -Compress

try {
    $response = Invoke-WebRequest `
        -Uri $uri `
        -Method POST `
        -Headers $headers `
        -Body $bodyJson `
        -SkipHttpErrorCheck

    Write-Host "StatusCode:" $response.StatusCode
    Write-Host "Body:"
    Write-Host $response.Content
}
catch {
    Write-Host "StatusCode:" $_.Exception.Response.StatusCode.value__
    Write-Host "Reason:" $_.Exception.Response.ReasonPhrase

    $errorBody = $_.Exception.Response.Content.ReadAsStringAsync().Result
    Write-Host "Body:"
    Write-Host $errorBody
}