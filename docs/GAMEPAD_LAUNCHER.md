# Gamepad Launcher

The gamepad launcher is an optional way to select recording or autonomous driving without starting each script directly. The standard [workflow](./WORKFLOW.md) uses the recording and driving commands directly.

Run it from the project root on the Raspberry Pi:

```bash
python -m tools.gamepad_launcher
```

Press **B** to start manual recording with motor control (`recording.record`), or **A** to start autonomous driving with `models/lane-following-model.pt` and the default 0.40 throttle cap. The default Xbox button indexes are B=1 and A=0. The mapping can be adjusted with `gamepad.menu_record_button` and `gamepad.menu_drive_button` in `config.local.yaml`. Keep the wheels lifted for initial motor tests and keep a physical way to disconnect power.

## Auto-start on reboot

From the project root, copy the provided systemd user unit:

```bash
mkdir -p ~/.config/systemd/user
cp tools/gamepad-launcher.service ~/.config/systemd/user/
```

The unit assumes the project lives in your home directory at `~/self-driving-car` with its `.venv`. If your username or project location differs, edit `WorkingDirectory` and `ExecStart` in the copied unit to match your setup.

Enable the service and start it now:

```bash
systemctl --user daemon-reload
sudo loginctl enable-linger "$USER"
systemctl --user enable --now gamepad-launcher.service
```

Check status and follow logs:

```bash
systemctl --user status gamepad-launcher.service
journalctl --user -u gamepad-launcher.service -f
```

Stop it temporarily:

```bash
systemctl --user stop gamepad-launcher.service
```

Stop it and disable auto-start:

```bash
systemctl --user disable --now gamepad-launcher.service
```
