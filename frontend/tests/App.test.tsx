import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { vi, beforeEach, describe, it, expect } from "vitest";
import App from "../src/App";
import { api, ApiError } from "../src/api";
import fixtures from "./fixtures.json";
import type { Metadata, Prediction } from "../src/types";

vi.mock("../src/api", async (importOriginal) => {
  const original = await importOriginal<typeof import("../src/api")>();
  return { ...original, api: { metadata: vi.fn(), predict: vi.fn() } };
});
vi.mock("react-chartjs-2", () => ({
  Bar: ({ "aria-label": label }: { "aria-label": string }) => (
    <div role="img" aria-label={label} />
  ),
  Doughnut: ({ "aria-label": label }: { "aria-label": string }) => (
    <div role="img" aria-label={label} />
  ),
}));
const metadata = fixtures.metadata as Metadata;
const prediction = fixtures.prediction as Prediction;
beforeEach(() => {
  vi.clearAllMocks();
  vi.mocked(api.metadata).mockResolvedValue(structuredClone(metadata));
  vi.mocked(api.predict).mockResolvedValue(structuredClone(prediction));
});
async function ready() {
  render(<App />);
  await screen.findByRole("button", { name: /Load sample profile/ });
}
async function sample() {
  await ready();
  await userEvent.click(
    screen.getByRole("button", { name: /Load sample profile/ }),
  );
}
async function calculate() {
  await sample();
  await userEvent.click(
    screen.getByRole("button", { name: /Calculate score/ }),
  );
  await screen.findByRole("heading", { name: "Your model analysis" });
}

describe("Metadata-driven survey", () => {
  it("starts with unanswered fields and exposes every group and field label", async () => {
    await ready();
    expect(screen.getByText("0 / 21 answered")).toBeInTheDocument();
    for (const group of metadata.groups) {
      await userEvent.click(
        screen.getByRole("button", { name: new RegExp(group) }),
      );
      for (const feature of metadata.features.filter(
        (f) => f.group === group,
      )) {
        const field = screen.getByLabelText(
          new RegExp(feature.label.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")),
        );
        expect(field).toHaveValue(feature.options.length ? "" : null);
      }
    }
  });
  it("requires answers before continuing", async () => {
    await ready();
    await userEvent.click(screen.getByRole("button", { name: "Continue" }));
    expect(screen.getByText(/unanswered or invalid field/)).toHaveAttribute(
      "role",
      "alert",
    );
    expect(api.predict).not.toHaveBeenCalled();
  });
  it("loads sample data, sends numbers, and resets without storing inputs", async () => {
    await calculate();
    const body = vi.mocked(api.predict).mock.calls[0][0];
    expect(Object.keys(body)).toHaveLength(21);
    expect(Object.values(body).every((v) => typeof v === "number")).toBe(true);
    expect(screen.getByText(/not your personal result/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Reset" }));
    expect(screen.getByText("0 / 21 answered")).toBeInTheDocument();
    expect(
      screen.queryByRole("heading", { name: "Your model analysis" }),
    ).not.toBeInTheDocument();
    expect(localStorage.length).toBe(0);
    expect(sessionStorage.length).toBe(0);
  });
  it("rejects invalid numeric values without a request", async () => {
    await sample();
    await userEvent.click(screen.getByRole("button", { name: /Vitals/ }));
    fireEvent.change(screen.getByLabelText(/Body mass index/), {
      target: { value: "9" },
    });
    await userEvent.click(
      screen.getByRole("button", { name: /Calculate score/ }),
    );
    expect(
      screen.getByText("Enter a number from 10 to 100."),
    ).toBeInTheDocument();
    expect(api.predict).not.toHaveBeenCalled();
  });
  it("marks existing results stale when an answer changes", async () => {
    await calculate();
    await userEvent.selectOptions(
      screen.getByLabelText(/Reported high blood pressure/),
      "0",
    );
    expect(screen.getByRole("status")).toHaveTextContent("out of date");
  });
  it("supports keyboard operation of sample action", async () => {
    await ready();
    const button = screen.getByRole("button", { name: /Load sample profile/ });
    button.focus();
    await userEvent.keyboard("{Enter}");
    expect(screen.getByText("21 / 21 answered")).toBeInTheDocument();
  });
});

describe("Results and failures", () => {
  it("labels probability spaces, shows null adjustment, and supplies chart tables", async () => {
    await calculate();
    expect(screen.getByText("Unavailable")).toBeInTheDocument();
    expect(
      screen.getByText(/uncalibrated Random Forest output/),
    ).toBeInTheDocument();
    expect(screen.getByText(/Saved decision threshold/)).toBeInTheDocument();
    expect(
      screen.getByRole("img", { name: /Top eight SHAP/ }),
    ).toBeInTheDocument();
    expect(screen.getByText("Contribution (pp)")).toBeInTheDocument();
    expect(screen.getByText("Z-score")).toBeInTheDocument();
    expect(screen.getByText(/These associations explain/)).toBeInTheDocument();
  });
  it("can render a separately labeled adjusted scenario", async () => {
    vi.mocked(api.predict).mockResolvedValue({
      ...prediction,
      adjusted_probability: 0.25,
      adjustment: { status: "scenario", reason: "Hypothetical test scenario" },
    });
    await calculate();
    expect(screen.getByText("25.0%")).toBeInTheDocument();
    expect(screen.getByText("Hypothetical test scenario")).toBeInTheDocument();
  });
  it("retries initial metadata failures", async () => {
    vi.mocked(api.metadata).mockRejectedValueOnce(
      new ApiError("The service could not be reached."),
    );
    render(<App />);
    await userEvent.click(
      await screen.findByRole("button", { name: "Retry connection" }),
    );
    await screen.findByRole("button", { name: /Load sample profile/ });
    expect(api.metadata).toHaveBeenCalledTimes(2);
  });
  it("shows loading and prevents duplicate requests", async () => {
    let resolve!: (value: Prediction) => void;
    vi.mocked(api.predict).mockReturnValue(
      new Promise((r) => {
        resolve = r;
      }),
    );
    await sample();
    await userEvent.click(
      screen.getByRole("button", { name: /Calculate score/ }),
    );
    expect(screen.getByRole("button", { name: /Calculating/ })).toBeDisabled();
    expect(api.predict).toHaveBeenCalledTimes(1);
    await act(async () => resolve(prediction));
  });
  it("does not accept a late response after the input changes", async () => {
    let resolve!: (value: Prediction) => void;
    vi.mocked(api.predict).mockReturnValue(
      new Promise((r) => {
        resolve = r;
      }),
    );
    await sample();
    await userEvent.click(
      screen.getByRole("button", { name: /Calculate score/ }),
    );
    await userEvent.selectOptions(
      screen.getByLabelText(/Reported high blood pressure/),
      "0",
    );
    await act(async () => resolve(prediction));
    expect(
      screen.queryByRole("heading", { name: "Your model analysis" }),
    ).not.toBeInTheDocument();
  });
  it("renders server validation errors and allows a retry", async () => {
    vi.mocked(api.predict).mockRejectedValueOnce(
      new ApiError("Check the highlighted answers.", [
        { field: "HighBP", message: "Invalid value." },
      ]),
    );
    await sample();
    await userEvent.click(
      screen.getByRole("button", { name: /Calculate score/ }),
    );
    await waitFor(() =>
      expect(
        screen.getByText("Check the highlighted answers."),
      ).toBeInTheDocument(),
    );
    expect(
      screen.getByLabelText(/Reported high blood pressure/),
    ).toHaveAttribute("aria-invalid", "true");
    expect(
      screen.getByRole("button", { name: /Calculate score/ }),
    ).toBeEnabled();
  });
});
