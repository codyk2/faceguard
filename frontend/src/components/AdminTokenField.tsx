import { useState } from "react";
import { IS_MOCK } from "../client";
import { readAdminToken, writeAdminToken } from "../lib/adminToken";

export default function AdminTokenField() {
  const [token, setToken] = useState(readAdminToken);
  if (IS_MOCK) return null;
  return (
    <label className="field">
      <span className="field-label">Admin token</span>
      <input
        type="password"
        value={token}
        onChange={(e) => {
          const value = e.target.value.trim();
          setToken(value);
          writeAdminToken(value);
        }}
        autoComplete="off"
      />
      <div className="hint">
        Printed by <code>make admin-token</code>.
      </div>
    </label>
  );
}
