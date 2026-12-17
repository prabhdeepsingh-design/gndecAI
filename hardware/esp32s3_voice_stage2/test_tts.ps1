# Test TTS endpoint directly
$headers = @{ "X-API-KEY" = "your_actual_api_key_here" }
$body = @{ text = "Hello from test"; language = "en" } | ConvertTo-Json

try {
    $resp = Invoke-WebRequest -Uri "http://192.168.1.12:8000/api/tts" `
        -Method POST `
        -Headers $headers `
        -ContentType "application/json" `
        -Body $body `
        -TimeoutSec 30

    Write-Host "Status: $($resp.StatusCode)"
    Write-Host "Content-Type: $($resp.Headers['Content-Type'])"
    Write-Host "Size: $($resp.RawContentLength) bytes"
    if ($resp.RawContentLength -gt 0) {
        Write-Host "TTS SUCCESS - audio received"
    }
} catch {
    Write-Host "ERROR: $($_.Exception.Message)"
}
