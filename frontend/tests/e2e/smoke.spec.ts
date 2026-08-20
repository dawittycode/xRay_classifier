import { test, expect } from "@playwright/test";

test("authenticated operations navigation loads every functional section", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Spine Triage AI" })).toBeVisible();
  if (await page.getByRole("button", { name: "Sign in" }).isVisible()) {
    await page.getByRole("button", { name: "Sign in" }).click();
  }
  await expect(page.getByText("No external telemetry")).toBeVisible();
  for (const [link, heading] of [
    ["Dashboard", "Dashboard"],
    ["Inbox / Studies", "Studies"],
    ["Datasets", "Datasets"],
    ["Build Model", "Build local model"],
    ["Validation", "Validation"],
    ["Models", "Models"],
    ["Audit", "Audit"],
    ["Settings", "Settings"],
  ]) {
    await page.getByRole("link", { name: link, exact: true }).click();
    await expect(page.getByRole("heading", { name: heading, exact: true })).toBeVisible();
  }
});
