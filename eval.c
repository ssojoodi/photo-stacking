#include <math.h>
#include <png.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  int w;
  int h;
  float *gray;
} Image;

typedef struct {
  int x0;
  int y0;
  int x1;
  int y1;
} Rect;

typedef struct {
  float no_ref_score;
  float ref_score;
  float final_score_01;
  float edge_strength_p97;
  float mean_concentration;
  float mean_ghost_ratio;
  float mean_spread;
  int sampled_edges;
} EvalReport;

static void free_image(Image *img) {
  if (img && img->gray) {
    free(img->gray);
    img->gray = NULL;
  }
  if (img) {
    img->w = 0;
    img->h = 0;
  }
}

static int cmp_float(const void *a, const void *b) {
  float fa = *(const float *)a;
  float fb = *(const float *)b;
  if (fa < fb) {
    return -1;
  }
  if (fa > fb) {
    return 1;
  }
  return 0;
}

static float clamp01(float x) {
  if (x < 0.0f) {
    return 0.0f;
  }
  if (x > 1.0f) {
    return 1.0f;
  }
  return x;
}

static int clamp_int(int v, int lo, int hi) {
  if (v < lo) {
    return lo;
  }
  if (v > hi) {
    return hi;
  }
  return v;
}

static int max_int(int a, int b) {
  return a > b ? a : b;
}

static int min_int(int a, int b) {
  return a < b ? a : b;
}

static int rect_width(Rect r) {
  return r.x1 - r.x0;
}

static int rect_height(Rect r) {
  return r.y1 - r.y0;
}

static Rect full_rect(int w, int h) {
  Rect r;
  r.x0 = 0;
  r.y0 = 0;
  r.x1 = w;
  r.y1 = h;
  return r;
}

static float percentile_from_copy(const float *arr, int n, float p) {
  if (n <= 0 || !arr) {
    return 0.0f;
  }
  if (p <= 0.0f) {
    p = 0.0f;
  }
  if (p >= 100.0f) {
    p = 100.0f;
  }
  float *tmp = (float *)malloc((size_t)n * sizeof(float));
  if (!tmp) {
    return 0.0f;
  }
  memcpy(tmp, arr, (size_t)n * sizeof(float));
  qsort(tmp, (size_t)n, sizeof(float), cmp_float);
  float idx = (p / 100.0f) * (float)(n - 1);
  int lo = (int)floorf(idx);
  int hi = (int)ceilf(idx);
  float t = idx - (float)lo;
  float out = tmp[lo] * (1.0f - t) + tmp[hi] * t;
  free(tmp);
  return out;
}

static bool read_png_grayscale(const char *path, Image *out) {
  memset(out, 0, sizeof(*out));
  FILE *fp = fopen(path, "rb");
  if (!fp) {
    fprintf(stderr, "Failed to open PNG: %s\n", path);
    return false;
  }

  png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
  if (!png) {
    fclose(fp);
    fprintf(stderr, "png_create_read_struct failed.\n");
    return false;
  }

  png_infop info = png_create_info_struct(png);
  if (!info) {
    png_destroy_read_struct(&png, NULL, NULL);
    fclose(fp);
    fprintf(stderr, "png_create_info_struct failed.\n");
    return false;
  }

  if (setjmp(png_jmpbuf(png))) {
    png_destroy_read_struct(&png, &info, NULL);
    fclose(fp);
    fprintf(stderr, "libpng error while reading: %s\n", path);
    return false;
  }

  png_init_io(png, fp);
  png_read_info(png, info);

  png_uint_32 width = png_get_image_width(png, info);
  png_uint_32 height = png_get_image_height(png, info);
  int bit_depth = png_get_bit_depth(png, info);
  int color_type = png_get_color_type(png, info);

  if (bit_depth == 16) {
    png_set_strip_16(png);
  }
  if (color_type == PNG_COLOR_TYPE_PALETTE) {
    png_set_palette_to_rgb(png);
  }
  if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) {
    png_set_expand_gray_1_2_4_to_8(png);
  }
  if (png_get_valid(png, info, PNG_INFO_tRNS)) {
    png_set_tRNS_to_alpha(png);
  }
  if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA) {
    png_set_gray_to_rgb(png);
  }
  if (!(color_type & PNG_COLOR_MASK_ALPHA) && !png_get_valid(png, info, PNG_INFO_tRNS)) {
    png_set_filler(png, 0xFF, PNG_FILLER_AFTER);
  }

  png_read_update_info(png, info);
  int channels = png_get_channels(png, info);
  png_size_t rowbytes = png_get_rowbytes(png, info);

  if (channels < 3) {
    png_destroy_read_struct(&png, &info, NULL);
    fclose(fp);
    fprintf(stderr, "Unexpected channel count in PNG: %s\n", path);
    return false;
  }

  png_bytep *rows = (png_bytep *)malloc((size_t)height * sizeof(png_bytep));
  if (!rows) {
    png_destroy_read_struct(&png, &info, NULL);
    fclose(fp);
    fprintf(stderr, "Out of memory allocating row pointers.\n");
    return false;
  }

  png_bytep pixels = (png_bytep)malloc((size_t)height * rowbytes);
  if (!pixels) {
    free(rows);
    png_destroy_read_struct(&png, &info, NULL);
    fclose(fp);
    fprintf(stderr, "Out of memory allocating PNG pixels.\n");
    return false;
  }

  for (png_uint_32 y = 0; y < height; ++y) {
    rows[y] = pixels + y * rowbytes;
  }
  png_read_image(png, rows);
  png_read_end(png, NULL);

  float *gray = (float *)malloc((size_t)width * (size_t)height * sizeof(float));
  if (!gray) {
    free(rows);
    free(pixels);
    png_destroy_read_struct(&png, &info, NULL);
    fclose(fp);
    fprintf(stderr, "Out of memory allocating grayscale image.\n");
    return false;
  }

  for (png_uint_32 y = 0; y < height; ++y) {
    png_bytep row = rows[y];
    for (png_uint_32 x = 0; x < width; ++x) {
      size_t i = (size_t)x * (size_t)channels;
      float r = (float)row[i + 0] / 255.0f;
      float g = (float)row[i + 1] / 255.0f;
      float b = (float)row[i + 2] / 255.0f;
      float a = (channels >= 4) ? ((float)row[i + 3] / 255.0f) : 1.0f;
      float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
      gray[(size_t)y * (size_t)width + (size_t)x] = luma * a;
    }
  }

  free(rows);
  free(pixels);
  png_destroy_read_struct(&png, &info, NULL);
  fclose(fp);

  out->w = (int)width;
  out->h = (int)height;
  out->gray = gray;
  return true;
}

static void compute_sobel(const float *gray, int w, int h, float *gx, float *gy, float *mag) {
  int n = w * h;
  for (int i = 0; i < n; ++i) {
    gx[i] = 0.0f;
    gy[i] = 0.0f;
    mag[i] = 0.0f;
  }

  for (int y = 1; y < h - 1; ++y) {
    for (int x = 1; x < w - 1; ++x) {
      int i = y * w + x;
      float p00 = gray[(y - 1) * w + (x - 1)];
      float p01 = gray[(y - 1) * w + x];
      float p02 = gray[(y - 1) * w + (x + 1)];
      float p10 = gray[y * w + (x - 1)];
      float p12 = gray[y * w + (x + 1)];
      float p20 = gray[(y + 1) * w + (x - 1)];
      float p21 = gray[(y + 1) * w + x];
      float p22 = gray[(y + 1) * w + (x + 1)];

      float sx = (-p00 - 2.0f * p10 - p20 + p02 + 2.0f * p12 + p22) * 0.25f;
      float sy = (-p00 - 2.0f * p01 - p02 + p20 + 2.0f * p21 + p22) * 0.25f;
      gx[i] = sx;
      gy[i] = sy;
      mag[i] = sqrtf(sx * sx + sy * sy);
    }
  }
}

static float bilinear_sample(const float *img, int w, int h, float x, float y) {
  if (x < 0.0f || y < 0.0f || x > (float)(w - 1) || y > (float)(h - 1)) {
    return 0.0f;
  }
  int x0 = (int)floorf(x);
  int y0 = (int)floorf(y);
  int x1 = x0 + 1;
  int y1 = y0 + 1;
  if (x1 >= w) {
    x1 = w - 1;
  }
  if (y1 >= h) {
    y1 = h - 1;
  }
  float tx = x - (float)x0;
  float ty = y - (float)y0;
  float v00 = img[y0 * w + x0];
  float v10 = img[y0 * w + x1];
  float v01 = img[y1 * w + x0];
  float v11 = img[y1 * w + x1];
  float v0 = v00 * (1.0f - tx) + v10 * tx;
  float v1 = v01 * (1.0f - tx) + v11 * tx;
  return v0 * (1.0f - ty) + v1 * ty;
}

static Rect dominant_edge_rect(const float *mag, int w, int h, float percentile) {
  int n = w * h;
  if (!mag || w < 16 || h < 16 || n <= 0) {
    return full_rect(w, h);
  }

  float thresh = percentile_from_copy(mag, n, percentile);
  uint8_t *mask = (uint8_t *)calloc((size_t)n, sizeof(uint8_t));
  int *queue = (int *)malloc((size_t)n * sizeof(int));
  if (!mask || !queue) {
    free(mask);
    free(queue);
    return full_rect(w, h);
  }

  for (int i = 0; i < n; ++i) {
    if (mag[i] > thresh) {
      mask[i] = 1;
    }
  }

  Rect best = full_rect(w, h);
  float best_score = -1.0f;
  int best_count = 0;

  for (int y = 1; y < h - 1; ++y) {
    for (int x = 1; x < w - 1; ++x) {
      int start = y * w + x;
      if (!mask[start]) {
        continue;
      }

      int qh = 0;
      int qt = 0;
      queue[qt++] = start;
      mask[start] = 0;

      int x0 = x;
      int y0 = y;
      int x1 = x + 1;
      int y1 = y + 1;
      int count = 0;
      double weight = 0.0;

      while (qh < qt) {
        int idx = queue[qh++];
        int cx = idx % w;
        int cy = idx / w;

        x0 = min_int(x0, cx);
        y0 = min_int(y0, cy);
        x1 = max_int(x1, cx + 1);
        y1 = max_int(y1, cy + 1);
        count++;
        weight += (double)mag[idx];

        for (int oy = -1; oy <= 1; ++oy) {
          for (int ox = -1; ox <= 1; ++ox) {
            if (ox == 0 && oy == 0) {
              continue;
            }
            int nx = cx + ox;
            int ny = cy + oy;
            if (nx <= 0 || nx >= w - 1 || ny <= 0 || ny >= h - 1) {
              continue;
            }
            int nidx = ny * w + nx;
            if (!mask[nidx]) {
              continue;
            }
            mask[nidx] = 0;
            queue[qt++] = nidx;
          }
        }
      }

      if (count < 24) {
        continue;
      }

      float score = (float)(weight * sqrt((double)count));
      if (score > best_score) {
        best_score = score;
        best_count = count;
        best.x0 = x0;
        best.y0 = y0;
        best.x1 = x1;
        best.y1 = y1;
      }
    }
  }

  free(mask);
  free(queue);

  if (best_count < 24) {
    return full_rect(w, h);
  }

  int pad_x = max_int(10, rect_width(best) / 6);
  int pad_y = max_int(10, rect_height(best) / 6);
  best.x0 = clamp_int(best.x0 - pad_x, 0, w - 1);
  best.y0 = clamp_int(best.y0 - pad_y, 0, h - 1);
  best.x1 = clamp_int(best.x1 + pad_x, best.x0 + 1, w);
  best.y1 = clamp_int(best.y1 + pad_y, best.y0 + 1, h);
  return best;
}

static bool resample_rect_to_image(const Image *src, Rect roi, int out_w, int out_h, Image *out) {
  if (!src || !src->gray || out_w < 16 || out_h < 16) {
    return false;
  }

  int roi_w = rect_width(roi);
  int roi_h = rect_height(roi);
  if (roi_w < 2 || roi_h < 2) {
    return false;
  }

  float *gray = (float *)malloc((size_t)out_w * (size_t)out_h * sizeof(float));
  if (!gray) {
    return false;
  }

  float scale_x = (float)roi_w / (float)out_w;
  float scale_y = (float)roi_h / (float)out_h;
  for (int y = 0; y < out_h; ++y) {
    float sy = (float)roi.y0 + ((float)y + 0.5f) * scale_y - 0.5f;
    for (int x = 0; x < out_w; ++x) {
      float sx = (float)roi.x0 + ((float)x + 0.5f) * scale_x - 0.5f;
      gray[y * out_w + x] = bilinear_sample(src->gray, src->w, src->h, sx, sy);
    }
  }

  out->w = out_w;
  out->h = out_h;
  out->gray = gray;
  return true;
}

static void choose_normalized_dims(Rect a, Rect b, int *out_w, int *out_h) {
  float aspect_a = (float)rect_width(a) / (float)max_int(rect_height(a), 1);
  float aspect_b = (float)rect_width(b) / (float)max_int(rect_height(b), 1);
  float aspect = sqrtf(fmaxf(aspect_a * aspect_b, 1e-6f));
  int major = 384;
  int minor = (int)lroundf((float)major / fmaxf(aspect, 1e-6f));
  if (aspect >= 1.0f) {
    *out_w = major;
    *out_h = clamp_int(minor, 160, 512);
  } else {
    *out_h = major;
    *out_w = clamp_int((int)lroundf((float)major * aspect), 160, 512);
  }
}

static bool build_normalized_views(const Image *stack_img, const Image *ref_img, Image *stack_view,
                                   Image *ref_view) {
  memset(stack_view, 0, sizeof(*stack_view));
  memset(ref_view, 0, sizeof(*ref_view));

  int stack_n = stack_img->w * stack_img->h;
  int ref_n = ref_img->w * ref_img->h;
  float *gx_s = (float *)malloc((size_t)stack_n * sizeof(float));
  float *gy_s = (float *)malloc((size_t)stack_n * sizeof(float));
  float *mag_s = (float *)malloc((size_t)stack_n * sizeof(float));
  float *gx_r = (float *)malloc((size_t)ref_n * sizeof(float));
  float *gy_r = (float *)malloc((size_t)ref_n * sizeof(float));
  float *mag_r = (float *)malloc((size_t)ref_n * sizeof(float));

  if (!gx_s || !gy_s || !mag_s || !gx_r || !gy_r || !mag_r) {
    free(gx_s);
    free(gy_s);
    free(mag_s);
    free(gx_r);
    free(gy_r);
    free(mag_r);
    return false;
  }

  compute_sobel(stack_img->gray, stack_img->w, stack_img->h, gx_s, gy_s, mag_s);
  compute_sobel(ref_img->gray, ref_img->w, ref_img->h, gx_r, gy_r, mag_r);

  Rect stack_roi = dominant_edge_rect(mag_s, stack_img->w, stack_img->h, 98.5f);
  Rect ref_roi = dominant_edge_rect(mag_r, ref_img->w, ref_img->h, 98.5f);

  int norm_w = 0;
  int norm_h = 0;
  choose_normalized_dims(stack_roi, ref_roi, &norm_w, &norm_h);

  bool ok = resample_rect_to_image(stack_img, stack_roi, norm_w, norm_h, stack_view) &&
            resample_rect_to_image(ref_img, ref_roi, norm_w, norm_h, ref_view);

  free(gx_s);
  free(gy_s);
  free(mag_s);
  free(gx_r);
  free(gy_r);
  free(mag_r);

  if (!ok) {
    free_image(stack_view);
    free_image(ref_view);
  }
  return ok;
}

static void chamfer_distance_map(const uint8_t *edge_map, int w, int h, float *dist) {
  const float INF = 1e9f;
  for (int i = 0; i < w * h; ++i) {
    dist[i] = edge_map[i] ? 0.0f : INF;
  }

  const float d1 = 1.0f;
  const float d2 = 1.41421356f;

  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      int i = y * w + x;
      float best = dist[i];
      if (x > 0) {
        float v = dist[i - 1] + d1;
        if (v < best) {
          best = v;
        }
      }
      if (y > 0) {
        float v = dist[i - w] + d1;
        if (v < best) {
          best = v;
        }
      }
      if (x > 0 && y > 0) {
        float v = dist[i - w - 1] + d2;
        if (v < best) {
          best = v;
        }
      }
      if (x + 1 < w && y > 0) {
        float v = dist[i - w + 1] + d2;
        if (v < best) {
          best = v;
        }
      }
      dist[i] = best;
    }
  }

  for (int y = h - 1; y >= 0; --y) {
    for (int x = w - 1; x >= 0; --x) {
      int i = y * w + x;
      float best = dist[i];
      if (x + 1 < w) {
        float v = dist[i + 1] + d1;
        if (v < best) {
          best = v;
        }
      }
      if (y + 1 < h) {
        float v = dist[i + w] + d1;
        if (v < best) {
          best = v;
        }
      }
      if (x > 0 && y + 1 < h) {
        float v = dist[i + w - 1] + d2;
        if (v < best) {
          best = v;
        }
      }
      if (x + 1 < w && y + 1 < h) {
        float v = dist[i + w + 1] + d2;
        if (v < best) {
          best = v;
        }
      }
      dist[i] = best;
    }
  }
}

static float distance_score(const uint8_t *support_map, const float *dist_map, int n, float sigma) {
  double sum = 0.0;
  double sum_d = 0.0;
  for (int i = 0; i < n; ++i) {
    if (!support_map[i]) {
      continue;
    }
    sum += 1.0;
    sum_d += (double)dist_map[i];
  }
  if (sum <= 0.0) {
    return 0.0f;
  }
  float mean_dist = (float)(sum_d / sum);
  float term = expf(-(mean_dist * mean_dist) / (2.0f * sigma * sigma));
  return clamp01(term);
}

static void estimate_best_shift_ncc(const float *a, const float *b, int w, int h, int max_shift,
                                    int stride, int *out_dx, int *out_dy) {
  float best = -1e9f;
  int best_dx = 0;
  int best_dy = 0;
  if (stride < 1) {
    stride = 1;
  }

  for (int dy = -max_shift; dy <= max_shift; ++dy) {
    int y0 = dy < 0 ? -dy : 0;
    int y1 = dy > 0 ? h - dy : h;
    for (int dx = -max_shift; dx <= max_shift; ++dx) {
      int x0 = dx < 0 ? -dx : 0;
      int x1 = dx > 0 ? w - dx : w;

      double sum_ab = 0.0;
      double sum_a2 = 0.0;
      double sum_b2 = 0.0;
      int count = 0;

      for (int y = y0; y < y1; y += stride) {
        int row_a = y * w;
        int row_b = (y + dy) * w;
        for (int x = x0; x < x1; x += stride) {
          float va = a[row_a + x];
          float vb = b[row_b + x + dx];
          sum_ab += (double)va * (double)vb;
          sum_a2 += (double)va * (double)va;
          sum_b2 += (double)vb * (double)vb;
          count++;
        }
      }

      if (count < 64) {
        continue;
      }
      double denom = sqrt(sum_a2 * sum_b2) + 1e-12;
      float ncc = (float)(sum_ab / denom);
      if (ncc > best) {
        best = ncc;
        best_dx = dx;
        best_dy = dy;
      }
    }
  }

  *out_dx = best_dx;
  *out_dy = best_dy;
}

static void shift_u8_map(const uint8_t *src, int w, int h, int dx, int dy, uint8_t *dst) {
  memset(dst, 0, (size_t)w * (size_t)h * sizeof(uint8_t));
  for (int y = 0; y < h; ++y) {
    int sy = y + dy;
    if (sy < 0 || sy >= h) {
      continue;
    }
    for (int x = 0; x < w; ++x) {
      int sx = x + dx;
      if (sx < 0 || sx >= w) {
        continue;
      }
      dst[y * w + x] = src[sy * w + sx];
    }
  }
}

static void compute_harris_response(const float *gx, const float *gy, int w, int h, float *response) {
  int n = w * h;
  for (int i = 0; i < n; ++i) {
    response[i] = 0.0f;
  }

  const float k = 0.04f;
  for (int y = 1; y < h - 1; ++y) {
    for (int x = 1; x < w - 1; ++x) {
      float sxx = 0.0f;
      float syy = 0.0f;
      float sxy = 0.0f;

      for (int oy = -1; oy <= 1; ++oy) {
        for (int ox = -1; ox <= 1; ++ox) {
          int idx = (y + oy) * w + (x + ox);
          float ix = gx[idx];
          float iy = gy[idx];
          sxx += ix * ix;
          syy += iy * iy;
          sxy += ix * iy;
        }
      }

      float det = sxx * syy - sxy * sxy;
      float trace = sxx + syy;
      response[y * w + x] = det - k * trace * trace;
    }
  }
}

static int build_point_map(const float *response, const float *mag, int w, int h, uint8_t *point_map) {
  int n = w * h;
  memset(point_map, 0, (size_t)n * sizeof(uint8_t));

  float mag_thresh = percentile_from_copy(mag, n, 94.0f);
  float resp_thresh = percentile_from_copy(response, n, 99.7f);
  int count = 0;

  for (int pass = 0; pass < 2 && count < 3; ++pass) {
    if (pass == 1) {
      resp_thresh = percentile_from_copy(response, n, 99.0f);
    }

    count = 0;
    memset(point_map, 0, (size_t)n * sizeof(uint8_t));
    for (int y = 2; y < h - 2; ++y) {
      for (int x = 2; x < w - 2; ++x) {
        int idx = y * w + x;
        float r = response[idx];
        if (r <= 0.0f || r < resp_thresh || mag[idx] < mag_thresh) {
          continue;
        }

        bool is_peak = true;
        for (int oy = -1; oy <= 1 && is_peak; ++oy) {
          for (int ox = -1; ox <= 1; ++ox) {
            if (ox == 0 && oy == 0) {
              continue;
            }
            int nidx = (y + oy) * w + (x + ox);
            if (response[nidx] > r) {
              is_peak = false;
              break;
            }
          }
        }
        if (!is_peak) {
          continue;
        }

        point_map[idx] = 1;
        count++;
      }
    }
  }

  return count;
}

static bool evaluate_alignment_quality(const Image *stack_img, const Image *ref_img, EvalReport *report) {
  memset(report, 0, sizeof(*report));

  if (!stack_img || !stack_img->gray || stack_img->w < 16 || stack_img->h < 16) {
    fprintf(stderr, "Invalid stack image.\n");
    return false;
  }

  int w = stack_img->w;
  int h = stack_img->h;
  int n = w * h;

  float *gx = (float *)malloc((size_t)n * sizeof(float));
  float *gy = (float *)malloc((size_t)n * sizeof(float));
  float *mag = (float *)malloc((size_t)n * sizeof(float));
  if (!gx || !gy || !mag) {
    fprintf(stderr, "Out of memory allocating gradient buffers.\n");
    free(gx);
    free(gy);
    free(mag);
    return false;
  }
  compute_sobel(stack_img->gray, w, h, gx, gy, mag);

  float p90 = percentile_from_copy(mag, n, 90.0f);
  float p97 = percentile_from_copy(mag, n, 97.0f);
  report->edge_strength_p97 = p97;

  int *edge_indices = (int *)malloc((size_t)n * sizeof(int));
  if (!edge_indices) {
    fprintf(stderr, "Out of memory allocating edge index buffer.\n");
    free(gx);
    free(gy);
    free(mag);
    return false;
  }

  int edge_count = 0;
  for (int y = 6; y < h - 6; ++y) {
    for (int x = 6; x < w - 6; ++x) {
      int i = y * w + x;
      if (mag[i] > p90) {
        edge_indices[edge_count++] = i;
      }
    }
  }

  if (edge_count < 128) {
    report->no_ref_score = 0.0f;
    report->final_score_01 = 0.0f;
    free(edge_indices);
    free(gx);
    free(gy);
    free(mag);
    return true;
  }

  int max_samples = 8000;
  int step = edge_count > max_samples ? (edge_count / max_samples) : 1;
  double sum_concentration = 0.0;
  double sum_ghost = 0.0;
  double sum_spread = 0.0;
  int used = 0;

  for (int k = 0; k < edge_count; k += step) {
    int i = edge_indices[k];
    int x = i % w;
    int y = i / w;
    float g = mag[i];
    if (g < 1e-7f) {
      continue;
    }
    float nx = gx[i] / g;
    float ny = gy[i] / g;

    float profile[9];
    double total = 0.0;
    float peak1 = -1.0f;
    float peak2 = -1.0f;
    int peak_idx = 0;
    for (int t = -4; t <= 4; ++t) {
      float sx = (float)x + nx * (float)t;
      float sy = (float)y + ny * (float)t;
      float v = bilinear_sample(mag, w, h, sx, sy);
      profile[t + 4] = v;
      total += (double)v;
      if (v > peak1) {
        peak1 = v;
        peak_idx = t + 4;
      }
    }

    if (total < 1e-8 || peak1 <= 0.0f) {
      continue;
    }

    for (int j = 0; j < 9; ++j) {
      if (abs(j - peak_idx) <= 1) {
        continue;
      }
      if (profile[j] > peak2) {
        peak2 = profile[j];
      }
    }
    if (peak2 < 0.0f) {
      peak2 = 0.0f;
    }

    double mu = 0.0;
    for (int j = 0; j < 9; ++j) {
      int t = j - 4;
      mu += (double)t * (double)profile[j];
    }
    mu /= total;
    double var = 0.0;
    for (int j = 0; j < 9; ++j) {
      int t = j - 4;
      double d = (double)t - mu;
      var += d * d * (double)profile[j];
    }
    var /= total;

    float concentration = (float)((double)peak1 / total);
    float ghost_ratio = peak2 / (peak1 + 1e-6f);
    float spread = (float)sqrt(var);

    sum_concentration += (double)concentration;
    sum_ghost += (double)ghost_ratio;
    sum_spread += (double)spread;
    used++;
  }

  report->sampled_edges = used;
  if (used < 64) {
    report->no_ref_score = 0.0f;
    report->final_score_01 = 0.0f;
    free(edge_indices);
    free(gx);
    free(gy);
    free(mag);
    return true;
  }

  float mean_concentration = (float)(sum_concentration / (double)used);
  float mean_ghost = (float)(sum_ghost / (double)used);
  float mean_spread = (float)(sum_spread / (double)used);

  report->mean_concentration = mean_concentration;
  report->mean_ghost_ratio = mean_ghost;
  report->mean_spread = mean_spread;

  float sharp_term = clamp01(p97 / 0.007f);
  float concentration_term = clamp01((mean_concentration - 0.14f) / 0.24f);
  float ghost_term = clamp01((0.95f - mean_ghost) / 0.95f);
  float spread_term = clamp01((2.4f - mean_spread) / 1.9f);
  float no_ref = 0.30f * sharp_term + 0.30f * concentration_term + 0.20f * ghost_term +
                 0.20f * spread_term;
  report->no_ref_score = clamp01(no_ref);

  float final_score = report->no_ref_score;

  if (ref_img && ref_img->gray) {
    Image stack_view;
    Image ref_view;
    if (!build_normalized_views(stack_img, ref_img, &stack_view, &ref_view)) {
      fprintf(stderr, "Failed to normalize stack/reference views for comparison.\n");
      free(edge_indices);
      free(gx);
      free(gy);
      free(mag);
      return false;
    }

    int rw = stack_view.w;
    int rh = stack_view.h;
    int rn = rw * rh;

    float *gx_r = (float *)malloc((size_t)rn * sizeof(float));
    float *gy_r = (float *)malloc((size_t)rn * sizeof(float));
    float *mag_r = (float *)malloc((size_t)rn * sizeof(float));
    float *gx_s_ref = (float *)malloc((size_t)rn * sizeof(float));
    float *gy_s_ref = (float *)malloc((size_t)rn * sizeof(float));
    float *mag_s_ref = (float *)malloc((size_t)rn * sizeof(float));
    float *corner_r = (float *)malloc((size_t)rn * sizeof(float));
    float *corner_s = (float *)malloc((size_t)rn * sizeof(float));
    uint8_t *edge_s = (uint8_t *)calloc((size_t)rn, sizeof(uint8_t));
    uint8_t *edge_r = (uint8_t *)calloc((size_t)rn, sizeof(uint8_t));
    uint8_t *edge_r_aligned = (uint8_t *)calloc((size_t)rn, sizeof(uint8_t));
    uint8_t *point_s = (uint8_t *)calloc((size_t)rn, sizeof(uint8_t));
    uint8_t *point_r = (uint8_t *)calloc((size_t)rn, sizeof(uint8_t));
    uint8_t *point_r_aligned = (uint8_t *)calloc((size_t)rn, sizeof(uint8_t));
    float *dist_to_r = (float *)malloc((size_t)rn * sizeof(float));
    float *dist_to_s = (float *)malloc((size_t)rn * sizeof(float));
    float *dist_to_point_s = (float *)malloc((size_t)rn * sizeof(float));

    if (!gx_r || !gy_r || !mag_r || !gx_s_ref || !gy_s_ref || !mag_s_ref || !corner_r ||
        !corner_s || !edge_s || !edge_r || !edge_r_aligned || !point_s || !point_r ||
        !point_r_aligned || !dist_to_r || !dist_to_s || !dist_to_point_s) {
      fprintf(stderr, "Out of memory allocating reference buffers.\n");
      free(gx_r);
      free(gy_r);
      free(mag_r);
      free(gx_s_ref);
      free(gy_s_ref);
      free(mag_s_ref);
      free(corner_r);
      free(corner_s);
      free(edge_s);
      free(edge_r);
      free(edge_r_aligned);
      free(point_s);
      free(point_r);
      free(point_r_aligned);
      free(dist_to_r);
      free(dist_to_s);
      free(dist_to_point_s);
      free_image(&stack_view);
      free_image(&ref_view);
      free(edge_indices);
      free(gx);
      free(gy);
      free(mag);
      return false;
    }

    compute_sobel(stack_view.gray, rw, rh, gx_s_ref, gy_s_ref, mag_s_ref);
    compute_sobel(ref_view.gray, rw, rh, gx_r, gy_r, mag_r);
    compute_harris_response(gx_s_ref, gy_s_ref, rw, rh, corner_s);
    compute_harris_response(gx_r, gy_r, rw, rh, corner_r);

    float p92_s = percentile_from_copy(mag_s_ref, rn, 92.0f);
    float p92_r = percentile_from_copy(mag_r, rn, 92.0f);

    int count_s = 0;
    int count_r = 0;
    for (int y = 1; y < rh - 1; ++y) {
      for (int x = 1; x < rw - 1; ++x) {
        int idx = y * rw + x;
        if (mag_s_ref[idx] > p92_s) {
          edge_s[idx] = 1;
          count_s++;
        }
        if (mag_r[idx] > p92_r) {
          edge_r[idx] = 1;
          count_r++;
        }
      }
    }

    int point_count_s = build_point_map(corner_s, mag_s_ref, rw, rh, point_s);
    int point_count_r = build_point_map(corner_r, mag_r, rw, rh, point_r);

    float ref_score = 0.0f;
    if (count_s > 32 && count_r > 32) {
      int dx = 0;
      int dy = 0;
      int max_shift = clamp_int(min_int(rw, rh) / 10, 12, 48);
      int stride = rw > 256 || rh > 256 ? 2 : 1;
      estimate_best_shift_ncc(mag_s_ref, mag_r, rw, rh, max_shift, stride, &dx, &dy);
      shift_u8_map(edge_r, rw, rh, dx, dy, edge_r_aligned);
      shift_u8_map(point_r, rw, rh, dx, dy, point_r_aligned);

      chamfer_distance_map(edge_r_aligned, rw, rh, dist_to_r);
      chamfer_distance_map(edge_s, rw, rh, dist_to_s);
      float s_to_r = distance_score(edge_s, dist_to_r, rn, 1.2f);
      float r_to_s = distance_score(edge_r_aligned, dist_to_s, rn, 1.2f);
      float point_score = 0.0f;
      if (point_count_r > 0) {
        float point_support = distance_score(point_r_aligned, dist_to_s, rn, 1.6f);
        point_score = point_support;
        if (point_count_s > 0) {
          chamfer_distance_map(point_s, rw, rh, dist_to_point_s);
          float point_to_point = distance_score(point_r_aligned, dist_to_point_s, rn, 1.2f);
          point_score = clamp01(0.6f * point_support + 0.4f * point_to_point);
        }
      }
      float ratio = (float)count_s / (float)count_r;
      float ratio_term = expf(-fabsf(logf(ratio + 1e-6f)));
      ref_score = clamp01(0.35f * s_to_r + 0.35f * r_to_s + 0.20f * point_score +
                          0.10f * ratio_term);
    } else {
      ref_score = 0.0f;
    }

    report->ref_score = ref_score;
    final_score = clamp01(0.35f * report->no_ref_score + 0.65f * report->ref_score);

    free(gx_r);
    free(gy_r);
    free(mag_r);
    free(gx_s_ref);
    free(gy_s_ref);
    free(mag_s_ref);
    free(corner_r);
    free(corner_s);
    free(edge_s);
    free(edge_r);
    free(edge_r_aligned);
    free(point_s);
    free(point_r);
    free(point_r_aligned);
    free(dist_to_r);
    free(dist_to_s);
    free(dist_to_point_s);
    free_image(&stack_view);
    free_image(&ref_view);
  }

  report->final_score_01 = final_score;
  free(edge_indices);
  free(gx);
  free(gy);
  free(mag);
  return true;
}

static void print_usage(const char *prog) {
  fprintf(stderr,
          "Usage: %s <stacked.png> [reference.png] [--verbose]\n"
          "Outputs one score in [0, 100], where larger is better alignment quality.\n",
          prog);
}

int main(int argc, char **argv) {
  const char *stack_path = NULL;
  const char *ref_path = NULL;
  bool verbose = false;

  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--verbose") == 0) {
      verbose = true;
      continue;
    }
    if (!stack_path) {
      stack_path = argv[i];
      continue;
    }
    if (!ref_path) {
      ref_path = argv[i];
      continue;
    }
    print_usage(argv[0]);
    return 2;
  }

  if (!stack_path) {
    print_usage(argv[0]);
    return 2;
  }

  Image stack_img;
  Image ref_img;
  memset(&stack_img, 0, sizeof(stack_img));
  memset(&ref_img, 0, sizeof(ref_img));

  if (!read_png_grayscale(stack_path, &stack_img)) {
    free_image(&stack_img);
    return 1;
  }

  if (ref_path) {
    if (!read_png_grayscale(ref_path, &ref_img)) {
      free_image(&stack_img);
      free_image(&ref_img);
      return 1;
    }
  }

  EvalReport report;
  if (!evaluate_alignment_quality(&stack_img, ref_path ? &ref_img : NULL, &report)) {
    free_image(&stack_img);
    free_image(&ref_img);
    return 1;
  }

  float score_100 = report.final_score_01 * 100.0f;
  printf("%.3f\n", score_100);

  if (verbose) {
    fprintf(stderr, "no_ref_score: %.6f\n", report.no_ref_score);
    if (ref_path) {
      fprintf(stderr, "ref_score: %.6f\n", report.ref_score);
    }
    fprintf(stderr, "edge_strength_p97: %.6f\n", report.edge_strength_p97);
    fprintf(stderr, "mean_concentration: %.6f\n", report.mean_concentration);
    fprintf(stderr, "mean_ghost_ratio: %.6f\n", report.mean_ghost_ratio);
    fprintf(stderr, "mean_spread: %.6f\n", report.mean_spread);
    fprintf(stderr, "sampled_edges: %d\n", report.sampled_edges);
  }

  free_image(&stack_img);
  free_image(&ref_img);
  return 0;
}
