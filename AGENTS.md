<!-- LOVABLE:BEGIN -->

> [!IMPORTANT]
> This project is connected to [Lovable](https://lovable.dev). Avoid rewriting
> published git history — force pushing, or rebasing/amending/squashing commits
> that are already pushed — as it rewrites history on Lovable's side and the
> user will likely lose their project history.
>
> Commits you push to the connected branch sync back to Lovable and show up in
> the editor, so keep the branch in a working state.

## What Lovable manages

Rules outside this block are the project's own. Change the pieces below in
Lovable, not by hand. With the [Lovable MCP](https://mcp.lovable.dev)
connected, `send_message` asks Lovable to do it; otherwise ask the user to
use the editor.

- **Database.** Do not add or edit `supabase/migrations/` or `drizzle/`.
  Ask Lovable to change the schema.
- **Generated files.** Do not edit a file whose header says it is automatically
  generated.
- **AI gateway.** Keep model calls on Lovable's gateway, and keep
  `LOVABLE_API_KEY` out of browser code.
- **Connectors.** Lovable provides native connectors. `list_connectors` shows
  which are enabled; `add_connector` only returns the dashboard link. When a
  connector is enabled, calls go through the connector gateway and need
  `LOVABLE_API_KEY`. When Lovable does not provide one, users can bring their
  own key and store it in Secrets.
- **Secrets.** Lovable manages them. Do not put secret values in the repo.

<!-- LOVABLE:END -->

- Voxel game: rules/settings in src/game/settings.ts (zustand), scene in src/game/World.tsx with one useFrame stepper reading useGame.getState(); every panel control must change a real render value (no fake toggles).
- Ray tracing only (src/game/path-tracer): the renderer is deterministic, every frame is already the final picture. Keep it grain-free — never put random sampling into it, never accumulate samples over frames, and never show a raster preview; the moving picture must look exactly like the settled one. Every panel control has to change a real render value.
- Shadows have two parts. The shape of the shadow comes from an exact traversal of the voxel grid along the light ray, so it lands where the geometry really blocks the light. The width of the penumbra comes from the voxel distance field (src/game/path-tracer/voxel-volume.ts, `buildVoxelDistanceField`), which holds the clearance to the nearest solid surface and is marched in the shader. A distance field alone cannot place a shadow: a voxel corner is shared by four cells, and the field, sampled at cell centres, never reaches zero there, so corner shadows are lost. Do not go back to a few binary shadow rays: they quantise the penumbra into visible steps and turn into grain once the primary ray is jittered per pixel.
- A shadowed surface also sees less of the sky. The sun visibility is computed once per pixel and attenuates the ambient bounce, otherwise the sky term fills the shadow in and it reads as washed out ("hư").
