import {
  Chart as ChartJS,
  ArcElement,
  CategoryScale,
  LinearScale,
  BarElement,
  Tooltip,
  Legend,
} from "chart.js";
import { Bar, Doughnut } from "react-chartjs-2";
import type { Metadata, Prediction } from "./types";
ChartJS.register(
  ArcElement,
  CategoryScale,
  LinearScale,
  BarElement,
  Tooltip,
  Legend,
);

const reduced = () =>
  typeof window !== "undefined" &&
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;
export const percent = (value: number) => `${(100 * value).toFixed(1)}%`;

export function Gauge({
  score,
  threshold,
}: {
  score: number;
  threshold: number;
}) {
  return (
    <div className="gauge-wrap">
      <Doughnut
        aria-label={`Source-dataset model score ${percent(score)}, threshold ${percent(threshold)}`}
        role="img"
        data={{
          labels: ["Model score", "Remainder"],
          datasets: [
            {
              data: [score, 1 - score],
              backgroundColor: ["#137c70", "#e7efec"],
              borderWidth: 0,
              borderRadius: 4,
            },
          ],
        }}
        options={{
          responsive: true,
          maintainAspectRatio: false,
          circumference: 180,
          rotation: 270,
          cutout: "84%",
          animation: reduced() ? false : { duration: 600 },
          plugins: { legend: { display: false }, tooltip: { enabled: false } },
        }}
      />
      <div className="gauge-number">
        <strong>{percent(score)}</strong>
        <span>calibrated source score</span>
      </div>
    </div>
  );
}

const contributionColors = { up: "#16835f", down: "#c04b52" };

export function ContributionChart({ result }: { result: Prediction }) {
  const top = [...result.explanation.contributions]
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
    .slice(0, 8);
  return (
    <div className="bar-chart">
      <Bar
        role="img"
        aria-label="Top eight SHAP contributions in percentage points of the base model probability; the full data table follows."
        data={{
          labels: top.map((c) => c.label),
          datasets: [
            {
              label: "Base probability contribution (percentage points)",
              data: top.map((c) => c.value * 100),
              backgroundColor: top.map((c) =>
                c.value > 0 ? contributionColors.up : contributionColors.down,
              ),
              borderRadius: 4,
            },
          ],
        }}
        options={{
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          animation: false,
          plugins: { legend: { display: false } },
          scales: {
            x: {
              title: {
                display: true,
                text: "Change in base probability (percentage points)",
              },
              grid: { color: "#eef0ef" },
            },
            y: { grid: { display: false }, ticks: { font: { size: 11 } } },
          },
        }}
      />
    </div>
  );
}

export function Comparison({
  result,
  metadata,
}: {
  result: Prediction;
  metadata: Metadata;
}) {
  const features = metadata.features.filter(
    (f) => f.name === "BMI" || f.name === "MentHlth" || f.name === "PhysHlth",
  );
  const points = features.map((f) => {
    const baseline = metadata.baselines.features[f.name];
    return {
      feature: f,
      raw: result.input[f.name],
      baseline,
      z:
        baseline.std > 0
          ? (result.input[f.name] - baseline.mean) / baseline.std
          : null,
    };
  });
  return (
    <>
      <div className="comparison-chart">
        <Bar
          role="img"
          aria-label="Your numeric inputs compared with training averages in standard deviations; exact values follow."
          data={{
            labels: points.map((p) => p.feature.label),
            datasets: [
              {
                label: "Standard deviations from training mean",
                data: points.map((p) => p.z),
                backgroundColor: "#608b99",
                borderRadius: 4,
              },
            ],
          }}
          options={{
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            animation: false,
            plugins: { legend: { display: false } },
            scales: {
              x: {
                title: {
                  display: true,
                  text: "Standard deviations from the training mean",
                },
              },
              y: { grid: { display: false }, ticks: { font: { size: 11 } } },
            },
          }}
        />
      </div>
      <div className="table-scroll">
        <table>
          <caption className="sr-only">
            Numeric comparisons with training averages
          </caption>
          <thead>
            <tr>
              <th>Measure</th>
              <th>Your value</th>
              <th>Train mean</th>
              <th>Z-score</th>
            </tr>
          </thead>
          <tbody>
            {points.map((p) => (
              <tr key={p.feature.name}>
                <td>{p.feature.label}</td>
                <td>
                  {p.raw} {p.feature.unit}
                </td>
                <td>{p.baseline.mean.toFixed(1)}</td>
                <td>
                  {p.z === null
                    ? "Unavailable (zero variance)"
                    : p.z.toFixed(2)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
