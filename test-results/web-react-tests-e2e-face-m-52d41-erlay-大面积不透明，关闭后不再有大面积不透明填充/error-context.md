# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: web-react\tests\e2e\face-mask.spec.ts >> 遮挡开启时 overlay 大面积不透明，关闭后不再有大面积不透明填充
- Location: web-react\tests\e2e\face-mask.spec.ts:90:1

# Error details

```
Error: browserType.launch: Executable doesn't exist at C:\Users\lfdxx\AppData\Local\ms-playwright\chromium_headless_shell-1243\chrome-headless-shell-win64\chrome-headless-shell.exe
╔════════════════════════════════════════════════════════════╗
║ Looks like Playwright was just installed or updated.       ║
║ Please run the following command to download new browsers: ║
║                                                            ║
║     npx playwright install                                 ║
║                                                            ║
║ <3 Playwright Team                                         ║
╚════════════════════════════════════════════════════════════╝
```