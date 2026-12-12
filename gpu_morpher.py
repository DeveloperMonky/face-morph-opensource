from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from scipy.spatial import Delaunay

from canvas_fit import FittedLayer

try:
    import moderngl
    HAS_MODERNGL = True
except ImportError:
    HAS_MODERNGL = False


VERTEX_SHADER = """
#version 330 core
in vec2 in_uv_a;
in vec2 in_uv_b;
uniform float u_alpha;
out vec2 v_uv_a;
out vec2 v_uv_b;

void main() {
    vec2 mid_uv = mix(in_uv_a, in_uv_b, u_alpha);
    v_uv_a = in_uv_a;
    v_uv_b = in_uv_b;
    vec2 ndc = mid_uv * 2.0 - 1.0;
    // Flip Y for screen coordinates
    ndc.y = -ndc.y;
    gl_Position = vec4(ndc, 0.0, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 330 core
in vec2 v_uv_a;
in vec2 v_uv_b;
uniform sampler2D u_tex_a;
uniform sampler2D u_tex_b;
uniform float u_alpha;
out vec4 frag_color;

void main() {
    vec4 ca = texture(u_tex_a, v_uv_a);
    vec4 cb = texture(u_tex_b, v_uv_b);
    frag_color = mix(ca, cb, u_alpha);
}
"""


class GpuFaceMorpher:
    """GPU-accelerated Delaunay triangle face morpher using ModernGL + hardware rasterizer."""

    MAX_CACHED_TEXTURES = 8

    def __init__(self, width: int = 640, height: int = 640, bg_bgr: Tuple[int, int, int] = (0, 0, 0)):
        self.width = int(width)
        self.height = int(height)
        self.bg_bgr = tuple(int(c) for c in bg_bgr)
        self.use_gpu = False
        self._ctx = None
        self._prog = None
        self._fbo = None
        self._color_rb = None
        self._mesh_cache: Dict[tuple, tuple] = {}
        self._tex_cache: Dict[int, object] = {}

        if HAS_MODERNGL:
            try:
                self._ctx = moderngl.create_standalone_context(require=330)
                self._prog = self._ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER)
                self._create_framebuffer()
                self.use_gpu = True
            except Exception:
                self.use_gpu = False
                self._ctx = None

    # ------------------------------------------------------------------ #
    def _create_framebuffer(self) -> None:
        self._color_rb = self._ctx.renderbuffer((self.width, self.height), 4)
        self._fbo = self._ctx.framebuffer(color_attachments=[self._color_rb])

    def clear_texture_cache(self) -> None:
        for tex in self._tex_cache.values():
            try:
                tex.release()
            except Exception:
                pass
        self._tex_cache.clear()

    def set_canvas(self, width: int, height: int, bg_bgr: Optional[Tuple[int, int, int]] = None) -> None:
        """Change the output size (and background). Cached textures belong to the old size -> dropped."""
        self.width, self.height = int(width), int(height)
        if bg_bgr is not None:
            self.bg_bgr = tuple(int(c) for c in bg_bgr)
        self.clear_texture_cache()
        if self.use_gpu and self._ctx is not None:
            for obj in (self._fbo, self._color_rb):
                try:
                    obj.release()
                except Exception:
                    pass
            self._create_framebuffer()

    def _get_texture(self, uid: Optional[int], img_bgr: np.ndarray):
        """Returns (texture, cached). Non-cached textures must be released by the caller."""
        if uid is not None and uid in self._tex_cache:
            return self._tex_cache[uid], True
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        tex = self._ctx.texture((self.width, self.height), 3, rgb.tobytes())
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        tex.repeat_x = False
        tex.repeat_y = False
        if uid is None:
            return tex, False
        while len(self._tex_cache) >= self.MAX_CACHED_TEXTURES:
            old_uid = next(iter(self._tex_cache))
            try:
                self._tex_cache.pop(old_uid).release()
            except Exception:
                pass
        self._tex_cache[uid] = tex
        return tex, True

    @staticmethod
    def _anchors(points: np.ndarray) -> np.ndarray:
        """Extra non-editable anchors so hair/neck/shoulders do not get dragged around:
        8 points on the image border + 8 on a ring around the face (clipped to the image)."""
        border = np.array([
            [0.0, 0.0], [0.5, 0.0], [1.0, 0.0],
            [1.0, 0.5], [1.0, 1.0], [0.5, 1.0],
            [0.0, 1.0], [0.0, 0.5],
        ], dtype=np.float32)
        lo, hi = points.min(axis=0), points.max(axis=0)
        c, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        dirs = np.array([[-1, -1], [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0]], dtype=np.float32)
        ring = np.clip(c + dirs * half * 1.9, 0.02, 0.98).astype(np.float32)
        return np.vstack([border, ring])

    @staticmethod
    def build_shared_mesh(points_a: np.ndarray, points_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vertex i of A is paired with vertex i of B. Anchors are appended and a Delaunay
        triangulation is computed on the average shape (same triangles for A, B and the blend)."""
        if points_a.shape != points_b.shape:
            raise ValueError(
                f"Landmark sets must have the same shape (got {points_a.shape} vs {points_b.shape})"
            )
        pa = np.vstack([points_a.astype(np.float32), GpuFaceMorpher._anchors(points_a)])
        pb = np.vstack([points_b.astype(np.float32), GpuFaceMorpher._anchors(points_b)])
        avg = 0.5 * (pa + pb)
        tri = Delaunay(avg)
        return pa, pb, tri.simplices.astype(np.int32)

    def _get_mesh(self, pts_a: np.ndarray, pts_b: np.ndarray):
        """Delaunay is expensive; cache it by the *content* of the landmarks so edits invalidate it."""
        key = (pts_a.tobytes(), pts_b.tobytes())
        hit = self._mesh_cache.get(key)
        if hit is None:
            if len(self._mesh_cache) > 64:
                self._mesh_cache.clear()
            hit = self.build_shared_mesh(pts_a, pts_b)
            self._mesh_cache[key] = hit
        return hit

    def render_pair_frame(
        self,
        img_a_bgr: np.ndarray,
        img_b_bgr: np.ndarray,
        pts_a_norm: np.ndarray,
        pts_b_norm: np.ndarray,
        simplices: np.ndarray,
        alpha: float,
        uid_a: Optional[int] = None,
        uid_b: Optional[int] = None,
    ) -> np.ndarray:
        """Both images must already be canvas-sized (see canvas_fit.fit_image_to_canvas):
        they are NOT resized here, so nothing gets stretched."""
        alpha = float(np.clip(alpha, 0.0, 1.0))
        size_hw = (self.height, self.width)
        if img_a_bgr.shape[:2] != size_hw or img_b_bgr.shape[:2] != size_hw:
            raise ValueError("Images must match the canvas size")

        if self.use_gpu and self._ctx is not None:
            tex_a, cached_a = self._get_texture(uid_a, img_a_bgr)
            tex_b, cached_b = self._get_texture(uid_b, img_b_bgr)

            # Vertex stream: [uv_a.x, uv_a.y, uv_b.x, uv_b.y] per triangle vertex
            v_data = np.hstack([pts_a_norm[simplices.ravel()], pts_b_norm[simplices.ravel()]]).astype(np.float32)
            vbo = self._ctx.buffer(v_data.tobytes())
            vao = self._ctx.vertex_array(self._prog, [(vbo, "2f 2f", "in_uv_a", "in_uv_b")])
            try:
                self._fbo.use()
                b, g, r = (c / 255.0 for c in self.bg_bgr)
                self._ctx.clear(r, g, b, 1.0)
                tex_a.use(location=0)
                tex_b.use(location=1)
                self._prog["u_tex_a"].value = 0
                self._prog["u_tex_b"].value = 1
                self._prog["u_alpha"].value = alpha
                vao.render(moderngl.TRIANGLES)
                raw = self._fbo.read(components=3, alignment=1)
            finally:
                vao.release()
                vbo.release()
                if not cached_a:
                    tex_a.release()
                if not cached_b:
                    tex_b.release()

            out_rgb = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3))
            # OpenGL framebuffer origin is bottom-left; flip vertically for OpenCV/UI
            out_rgb = np.flipud(out_rgb)
            return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

        # CPU fallback (no OpenGL context available)
        mid_pts = (1.0 - alpha) * pts_a_norm + alpha * pts_b_norm
        size = np.array([self.width, self.height], dtype=np.float32)
        px_a, px_b, px_m = pts_a_norm * size, pts_b_norm * size, mid_pts * size

        warp_a = np.empty_like(img_a_bgr)
        warp_b = np.empty_like(img_b_bgr)
        warp_a[:] = self.bg_bgr
        warp_b[:] = self.bg_bgr
        for tri in simplices:
            self._warp_triangle(img_a_bgr, warp_a, px_a[tri], px_m[tri])
            self._warp_triangle(img_b_bgr, warp_b, px_b[tri], px_m[tri])

        blended = (1.0 - alpha) * warp_a.astype(np.float32) + alpha * warp_b.astype(np.float32)
        return np.clip(blended, 0, 255).astype(np.uint8)

    @staticmethod
    def _warp_triangle(src_img: np.ndarray, dst_img: np.ndarray, tri_src: np.ndarray, tri_dst: np.ndarray) -> None:
        """Affine-warp one triangle of src_img onto dst_img (works on bounding rects only)."""
        h, w = src_img.shape[:2]
        rs = cv2.boundingRect(tri_src.astype(np.float32))
        rd = cv2.boundingRect(tri_dst.astype(np.float32))
        sx0, sy0 = max(0, rs[0]), max(0, rs[1])
        sx1, sy1 = min(w, rs[0] + rs[2] + 1), min(h, rs[1] + rs[3] + 1)
        dx0, dy0 = max(0, rd[0]), max(0, rd[1])
        dx1, dy1 = min(w, rd[0] + rd[2] + 1), min(h, rd[1] + rd[3] + 1)
        if sx1 <= sx0 or sy1 <= sy0 or dx1 <= dx0 or dy1 <= dy0:
            return
        t_src = (tri_src - np.array([sx0, sy0], dtype=np.float32)).astype(np.float32)
        t_dst = (tri_dst - np.array([dx0, dy0], dtype=np.float32)).astype(np.float32)
        try:
            m = cv2.getAffineTransform(t_src, t_dst)
        except cv2.error:
            return
        patch = cv2.warpAffine(
            src_img[sy0:sy1, sx0:sx1], m, (dx1 - dx0, dy1 - dy0),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
        )
        mask = np.zeros((dy1 - dy0, dx1 - dx0), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(t_dst * 16).astype(np.int32), 1, lineType=cv2.LINE_8, shift=4)
        region = dst_img[dy0:dy1, dx0:dx1]
        region[mask > 0] = patch[mask > 0]

    def get_frame_at_time(
        self,
        layers: List[FittedLayer],
        t_seconds: float,
        face_duration: float = 1.0,
        transition_speed: float = 1.0,
    ) -> np.ndarray:
        """
        Each face stays visible for `face_duration`, then transitions to the next one at a rate
        governed by `transition_speed`. `layers` are canvas-sized (FittedLayer).
        """
        n = len(layers)
        if n == 0:
            raise ValueError("No layers to render")
        if n == 1:
            return layers[0].image.copy()

        face_dur = max(0.1, float(face_duration))
        speed = max(0.1, float(transition_speed))
        trans_dur = 1.0 / speed
        seg_dur = face_dur + trans_dur
        total_dur = n * seg_dur

        t_wrapped = max(0.0, min(float(t_seconds), total_dur))
        seg_idx = min(int(t_wrapped // seg_dur), n - 1)
        local_t = t_wrapped - seg_idx * seg_dur

        a = layers[seg_idx]
        b = layers[(seg_idx + 1) % n]

        alpha = 0.0 if local_t <= face_dur else min(1.0, (local_t - face_dur) / trans_dur)
        pa_m, pb_m, simplices = self._get_mesh(a.points_norm, b.points_norm)
        return self.render_pair_frame(a.image, b.image, pa_m, pb_m, simplices, alpha, a.uid, b.uid)
