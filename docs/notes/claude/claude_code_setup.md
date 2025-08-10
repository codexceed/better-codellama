# Claude Code Setup

## Hooks

### Notifications

### WSL2
1. Install [`BurntToast`](https://github.com/Windos/BurntToast) via powershell as admin.

2. Setup the following notification hook for claude code.
    ```json
    {
    "$schema": "https://json.schemastore.org/claude-code-settings.json",
    "feedbackSurveyState": {
        "lastShownTime": 1754099303368
    },
    "hooks": {
        "Notification": [
        {
            "matcher": "",
            "hooks": [
            {
                "type": "command",
                "command": "powershell.exe -Command \"New-BurntToastNotification -Text 'Claude', 'Need your input'\""
            }
            ]
        }
        ]
    
    ```