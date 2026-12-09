// Dev-only corner picker for mock scenarios (rendered only when VITE_MOCK=1).
import { useState } from "react";
import { getMockScenario, MOCK_SCENARIOS, setMockScenario, type MockScenario } from "../lib/mockScenario";

export default function MockPanel() {
  const [value, setValue] = useState<MockScenario>(getMockScenario);
  return (
    <label className="mock-panel" title="Dev only: forces a decision or error in mock mode. Also settable with ?mock=<scenario>.">
      <span>Mock scenario</span>
      <select
        value={value}
        onChange={(e) => {
          const v = e.target.value as MockScenario;
          setMockScenario(v);
          setValue(v);
          // Keep the URL in step so a reload shows the same scenario.
          const url = new URL(window.location.href);
          url.searchParams.set("mock", v);
          window.history.replaceState(null, "", url);
        }}
      >
        {MOCK_SCENARIOS.map((s) => (
          <option key={s.value} value={s.value}>
            {s.label}
          </option>
        ))}
      </select>
    </label>
  );
}
