# ESP32-S3 Voice Assistant (Stage 2.2)

Hardware firmware for the GNDEC AI College Assistant wireless voice terminal (`ESP32-S3-N16R8` + `INMP441` microphone + `MAX98357A` speaker amplifier).

## Pinout

| Signal | GPIO |
|---|---:|
| I2S BCLK | 4 |
| I2S WS / LRC | 5 |
| INMP441 SD (Mic) | 6 |
| MAX98357A DIN (Speaker) | 7 |
| BOOT Trigger | 0 |

## Configuration (`secrets.h`)

Create `hardware/esp32s3_voice_stage2/secrets.h` (gitignored) with:

```cpp
#pragma once
#define WIFI_SSID       "YOUR_WIFI_SSID"
#define WIFI_PASSWORD   "YOUR_WIFI_PASSWORD"
#define BACKEND_HOST    "YOUR_LAPTOP_LAN_IP"
#define BACKEND_PORT    8000
#define DEVICE_API_KEY  "YOUR_BACKEND_API_KEY"
```

## Compile & Upload (`arduino-cli`)

Use the UART0 serial configuration (avoid `CDCOnBoot=cdc` so Serial Monitor output appears on the USB-UART COM port):

```powershell
arduino-cli compile --fqbn "esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,UploadSpeed=115200" hardware\esp32s3_voice_stage2
arduino-cli upload -p COM10 --fqbn "esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,UploadSpeed=115200" hardware\esp32s3_voice_stage2
```
