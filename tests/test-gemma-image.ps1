$uri = "http://localhost:4000/v1/chat/completions"

$headers = @{
    Authorization = "Bearer local-key"
    "Content-Type" = "application/json"
}

$imageBytes = [System.IO.File]::ReadAllBytes("./test.jpg")
$imageBase64 = [Convert]::ToBase64String($imageBytes)
$imageDataUrl = "data:image/jpeg;base64,$imageBase64"

$bodyObject = @{
    model = "google/gemma-4-E4B-it"
    messages = @(
        @{
            role = "user"
            content = @(
                @{
                    type = "text"
                    text = "Describe this image."
                },
                @{
                    type = "image_url"
                    image_url = @{
                        url = $imageDataUrl
                    }
                }
            )
        }
    )
}

$bodyJson = $bodyObject | ConvertTo-Json -Depth 20 -Compress

try {
    $response = Invoke-RestMethod -Uri $uri -Method POST -Headers $headers -Body $bodyJson
    $response | ConvertTo-Json -Depth 100
}
catch {
    $_.Exception.Response.GetResponseStream() |
        ForEach-Object {
            $reader = New-Object System.IO.StreamReader($_)
            $reader.ReadToEnd()
        }
}