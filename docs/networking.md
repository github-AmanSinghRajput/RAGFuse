# Networking (LAN)

Tips for running LM Studio or Ollama on a Windows host and accessing them from another machine.

## Find your Windows IP

Open Command Prompt and run:

```
ipconfig
```

Use the IPv4 address of your active adapter (e.g., `192.168.1.7`).

## Firewall rules

Allow inbound TCP for the port you use:

- LM Studio default: `1234`
- Ollama default: `11434`

PowerShell one-liner (adjust port):

```
New-NetFirewallRule -DisplayName "LM Studio" -Direction Inbound -Action Allow -Protocol TCP -LocalPort 1234
New-NetFirewallRule -DisplayName "Ollama"     -Direction Inbound -Action Allow -Protocol TCP -LocalPort 11434
```

## Common pitfalls

- Wrong IP: laptops change networks; re-run `ipconfig`.
- Blocked port: add firewall rule or temporarily disable firewall to test.
- Different subnet/VLAN: ensure both machines are on the same LAN.
- Service not running: verify with `curl http://<WIN-IP>:<PORT>/...` from the client.

