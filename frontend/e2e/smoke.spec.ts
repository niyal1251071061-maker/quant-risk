import fs from "node:fs";
import path from "node:path";
import { expect, test } from "@playwright/test";

test.describe("QuantRisk Live E2E Smoke Suite", () => {
  let pageErrors: string[] = [];
  let consoleErrors: string[] = [];

  test.beforeEach(async ({ page }) => {
    pageErrors = [];
    consoleErrors = [];
    page.on("pageerror", (err) => {
      pageErrors.push(err.message);
    });
    page.on("console", (msg) => {
      if (msg.type() === "error") {
        consoleErrors.push(msg.text());
      }
    });
  });

  test.afterEach(async () => {
    expect(pageErrors, `Uncaught pageerror events: ${pageErrors.join(" | ")}`).toEqual([]);
    expect(consoleErrors, `Console error events: ${consoleErrors.join(" | ")}`).toEqual([]);
  });

  test("renders NIFTY 50 overview, exports valid PDF, switches shields & markets, toggles mode, and navigates all 6 tabs", async ({
    page,
  }, testInfo) => {
    await page.goto("/", { waitUntil: "domcontentloaded" });

    // 1. Verify NIFTY 50 Overview renders cleanly
    await expect(page.getByText("Market Danger Score")).toBeVisible();
    await expect(page.getByText("Strategy Signal — NIFTY 50 (India)")).toBeVisible();
    await expect(page.getByText("λ = 0.50").first()).toBeVisible();

    const downloadBtn = page.getByRole("button", { name: "Download PDF Brief" });
    await expect(downloadBtn).toBeVisible();
    await expect(downloadBtn).toBeEnabled();

    // 2. Click Download PDF Brief and verify non-zero .pdf download
    const downloadPromise = page.waitForEvent("download");
    await downloadBtn.click();
    const download = await downloadPromise;

    const suggestedName = download.suggestedFilename();
    expect(suggestedName).toMatch(/^QuantRisk_Brief_NIFTY50_.*\.pdf$/);

    const savedPdfPath = testInfo.outputPath(path.basename(suggestedName));
    await download.saveAs(savedPdfPath);
    const pdfStats = fs.statSync(savedPdfPath);
    expect(pdfStats.size).toBeGreaterThan(1000);
    const pdfHeader = fs.readFileSync(savedPdfPath, { encoding: "latin1" }).slice(0, 5);
    expect(pdfHeader).toBe("%PDF-");
    console.log(`PDF_DOWNLOAD_FILE=${suggestedName}`);
    console.log(`PDF_DOWNLOAD_BYTES=${pdfStats.size}`);

    // 3. Switch risk shield to Strict (λ=1.0)
    await page.getByRole("button", { name: /Strict/i }).click();
    await expect(page.getByText("λ = 1.00").first()).toBeVisible();

    // 4. Switch markets: S&P 500 (US) and Gold ETF (Safe Haven)
    await page.getByRole("button", { name: "S&P 500 (US)" }).click();
    await expect(page.getByText("Strategy Signal — S&P 500 (US)")).toBeVisible();

    await page.getByRole("button", { name: "Gold ETF (Safe Haven)" }).click();
    await expect(page.getByText("Strategy Signal — Gold ETF (Safe Haven)")).toBeVisible();

    // Return to NIFTY 50 (India)
    await page.getByRole("button", { name: "NIFTY 50 (India)" }).click();
    await expect(page.getByText("Strategy Signal — NIFTY 50 (India)")).toBeVisible();

    // 5. Toggle Simple Mode <-> Quant Mode
    const modeSwitch = page.getByRole("switch", { name: "Toggle Simple or Quant mode" });
    await expect(modeSwitch).toBeVisible();
    await modeSwitch.click();
    await expect(page.getByText("Quant Mode").first()).toBeVisible();
    await modeSwitch.click();
    await expect(page.getByText("Simple Mode").first()).toBeVisible();

    // 6. Click through all 6 tabs cleanly and run a Portfolio Mixer preset
    await page.getByRole("button", { name: "Portfolio Crash Simulator" }).click();
    await expect(page.getByText(/Crash Simulator|Simulation|Portfolio Value/i).first()).toBeVisible();

    await page.getByRole("button", { name: "Portfolio Mixer" }).click();
    const presetBtn = page.getByRole("button", {
      name: "Defensive Gold Tilt (20/0/25/15/40)",
    });
    await expect(presetBtn).toBeVisible();
    await presetBtn.click();
    await expect(page.getByText(/Cross-Market Correlation|Portfolio Mix/i).first()).toBeVisible();

    await page.getByRole("button", { name: "Model Comparison" }).click();
    await expect(page.getByText(/Walk-Forward|Benchmark|Sortino/i).first()).toBeVisible();

    await page.getByRole("button", { name: "Why This Signal?" }).click();
    await expect(page.getByText(/SHAP|Feature Importance|Explainability/i).first()).toBeVisible();

    await page.getByRole("button", { name: "User Guide & Full Forms" }).click();
    await expect(page.getByText(/Full Forms|Glossary|Quick Guide/i).first()).toBeVisible();

    await page.getByRole("button", { name: "Overview & Risk Shield" }).click();
    await expect(page.getByText("Market Danger Score")).toBeVisible();
  });
});
