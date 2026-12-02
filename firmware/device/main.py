# main.py -- AgriWorld world-model lab on the ESP32-S3.
# Boot: load the GRU model, bring up WiFi (STA or AP), serve the API + dashboard.
import gc
import time

import gru
import server


def main():
    t0 = time.ticks_ms()
    n = gru.load("/weights/model.bin")
    t1 = time.ticks_ms()
    print("AgriWorld boot: model %d bytes in %.2fs · free mem %d"
          % (n, (t1 - t0) / 1000, gc.mem_free()))

    ip_sta, ip_ap, mode = server.setup_wifi()
    print("WiFi: %s" % mode)
    if ip_sta:
        print("  home WiFi (STA):  http://%s/" % ip_sta)
    print("  hotspot (AP):  join SSID '%s' (pass '%s') then open http://%s/"
          % (server.config.AP_SSID, server.config.AP_PASSWORD, ip_ap))
    print("REST API: /api/info /api/predict /api/scenario /api/evaluate")

    server.serve(port=80)


main()
