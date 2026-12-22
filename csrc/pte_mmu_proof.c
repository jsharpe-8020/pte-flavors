/*
 * Portable native OS page-table (`mmap`) proof for pte-flavors.
 *
 * Works natively on BOTH:
 *   - Linux x86-64/ARM64 (4 KiB pages, /proc/<pid>/smaps_rollup shared-RAM check)
 *   - macOS Apple Silicon (16 KiB pages, Darwin mach/posix mmap)
 *
 * Zero external dependencies: includes minimal inline SHA-256.
 * Compile:
 *   macOS: cc -O3 -Wall csrc/pte_mmu_proof.c -o /tmp/pte_mmu_proof -lm
 *   Linux: gcc -O3 -Wall -pthread csrc/pte_mmu_proof.c -o /tmp/pte_mmu_proof -lm
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* ---- Minimal standalone SHA-256 ---- */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    uint32_t datalen;
} SHA256_CTX;

static const uint32_t K256[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};

#define ROR32(x,n) (((x) >> (n)) | ((x) << (32 - (n))))

static void sha256_transform(SHA256_CTX *ctx, const uint8_t d[64]) {
    uint32_t m[64], a, b, c, dd, e, f, g, h, t1, t2;
    for (int i = 0; i < 16; ++i)
        m[i] = ((uint32_t)d[i*4] << 24) | ((uint32_t)d[i*4+1] << 16) | ((uint32_t)d[i*4+2] << 8) | d[i*4+3];
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = ROR32(m[i-15],7) ^ ROR32(m[i-15],18) ^ (m[i-15] >> 3);
        uint32_t s1 = ROR32(m[i-2],17) ^ ROR32(m[i-2],19) ^ (m[i-2] >> 10);
        m[i] = m[i-16] + s0 + m[i-7] + s1;
    }
    a=ctx->state[0]; b=ctx->state[1]; c=ctx->state[2]; dd=ctx->state[3];
    e=ctx->state[4]; f=ctx->state[5]; g=ctx->state[6]; h=ctx->state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = ROR32(e,6) ^ ROR32(e,11) ^ ROR32(e,25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        t1 = h + S1 + ch + K256[i] + m[i];
        uint32_t S0 = ROR32(a,2) ^ ROR32(a,13) ^ ROR32(a,22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        t2 = S0 + maj;
        h=g; g=f; f=e; e=dd+t1; dd=c; c=b; b=a; a=t1+t2;
    }
    ctx->state[0]+=a; ctx->state[1]+=b; ctx->state[2]+=c; ctx->state[3]+=dd;
    ctx->state[4]+=e; ctx->state[5]+=f; ctx->state[6]+=g; ctx->state[7]+=h;
}

static void sha256_init(SHA256_CTX *ctx) {
    ctx->datalen = 0; ctx->bitlen = 0;
    ctx->state[0]=0x6a09e667; ctx->state[1]=0xbb67ae85; ctx->state[2]=0x3c6ef372; ctx->state[3]=0xa54ff53a;
    ctx->state[4]=0x510e527f; ctx->state[5]=0x9b05688c; ctx->state[6]=0x1f83d9ab; ctx->state[7]=0x5be0cd19;
}

static void sha256_update(SHA256_CTX *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512;
            ctx->datalen = 0;
        }
    }
}

static void sha256_file_hex(const char *path, char hex_out[65]) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open sha256"); exit(1); }
    SHA256_CTX ctx;
    sha256_init(&ctx);
    uint8_t buf[65536];
    ssize_t n;
    while ((n = read(fd, buf, sizeof(buf))) > 0) sha256_update(&ctx, buf, (size_t)n);
    close(fd);
    uint32_t i = ctx.datalen;
    ctx.data[i++] = 0x80;
    if (i > 56) {
        while (i < 64) ctx.data[i++] = 0;
        sha256_transform(&ctx, ctx.data);
        i = 0;
    }
    while (i < 56) ctx.data[i++] = 0;
    ctx.bitlen += (uint64_t)ctx.datalen * 8;
    for (int k = 0; k < 8; ++k) ctx.data[63 - k] = (uint8_t)(ctx.bitlen >> (k * 8));
    sha256_transform(&ctx, ctx.data);
    static const char *hex = "0123456789abcdef";
    for (int k = 0; k < 8; ++k) {
        uint32_t v = ctx.state[k];
        for (int b = 3; b >= 0; --b) {
            uint8_t byte = (uint8_t)((v >> (b * 8)) & 0xff);
            hex_out[k*8 + (3-b)*2]     = hex[byte >> 4];
            hex_out[k*8 + (3-b)*2 + 1] = hex[byte & 0xf];
        }
    }
    hex_out[64] = '\0';
}

/* ---- PTEADPT1 reader ---- */
typedef struct {
    uint16_t layer_slot;
    uint8_t  tensor_kind;
    uint8_t  flags;
    uint16_t page_a;
    uint16_t page_b;
} PteEntry;

typedef struct {
    uint32_t page_bytes;
    uint32_t num_entries;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    PteEntry *entries;
} PteFile;

static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0]) | ((uint16_t)p[1] << 8));
}

static int read_full(int fd, uint8_t *buf, size_t n) {
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, buf + got, n - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static PteFile load_pte(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open pte"); exit(1); }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat pte"); close(fd); exit(1); }
    if (st.st_size < 32) {
        fprintf(stderr, "invalid PTEADPT1 header (truncated): %s\n", path);
        close(fd);
        exit(1);
    }
    size_t fsz = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(fsz);
    if (!buf) { fprintf(stderr, "oom pte\n"); close(fd); exit(1); }
    if (read_full(fd, buf, fsz) != 0) {
        perror("read pte");
        free(buf);
        close(fd);
        exit(1);
    }
    close(fd);
    if (memcmp(buf, "PTEADPT1", 8) != 0) {
        fprintf(stderr, "invalid PTEADPT1 magic: %s\n", path);
        free(buf);
        exit(1);
    }
    uint32_t version = rd_u32(buf + 8);
    uint32_t mode = rd_u32(buf + 12);
    if (version != 1 || mode != 1) {
        fprintf(stderr, "unsupported PTEADPT1 version=%u mode=%u: %s\n", version, mode, path);
        free(buf);
        exit(1);
    }
    PteFile f;
    f.page_bytes = rd_u32(buf + 16);
    f.num_entries = rd_u32(buf + 20);
    f.hidden_size = rd_u32(buf + 24);
    f.intermediate_size = rd_u32(buf + 28);
    if (f.page_bytes == 0 || (f.page_bytes & (f.page_bytes - 1)) != 0) {
        fprintf(stderr, "invalid page_bytes=%u: %s\n", f.page_bytes, path);
        free(buf);
        exit(1);
    }
    if (f.hidden_size == 0 || f.intermediate_size == 0) {
        fprintf(stderr, "invalid dims in header: %s\n", path);
        free(buf);
        exit(1);
    }
    if (fsz != 32 + (size_t)f.num_entries * 8) {
        fprintf(stderr, "bad pte length: %s\n", path);
        free(buf);
        exit(1);
    }
    if (f.num_entries == 0) {
        f.entries = NULL;
    } else {
        f.entries = (PteEntry *)malloc(sizeof(PteEntry) * f.num_entries);
        if (!f.entries) { fprintf(stderr, "oom pte entries\n"); free(buf); exit(1); }
    }
    for (uint32_t i = 0; i < f.num_entries; ++i) {
        const uint8_t *e = buf + 32 + i * 8;
        f.entries[i].layer_slot = rd_u16(e);
        f.entries[i].tensor_kind = e[2];
        f.entries[i].flags = e[3];
        f.entries[i].page_a = rd_u16(e + 4);
        f.entries[i].page_b = rd_u16(e + 6);
        if (f.entries[i].flags != 0 || f.entries[i].tensor_kind > 1 || f.entries[i].page_a == f.entries[i].page_b) {
            fprintf(stderr, "invalid pte entry %u (kind=%u flags=%u pa=%u pb=%u): %s\n",
                    i, (unsigned)f.entries[i].tensor_kind, (unsigned)f.entries[i].flags,
                    (unsigned)f.entries[i].page_a, (unsigned)f.entries[i].page_b, path);
            free(f.entries);
            free(buf);
            exit(1);
        }
    }
    free(buf);
    return f;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int apply_swaps_mmap(uint8_t *base, int fd, off_t slot_off, size_t n_pages, uint32_t page_bytes, const PteFile *pf, uint16_t layer_slot, uint8_t tensor_kind) {
    size_t *v2p = (size_t *)malloc(n_pages * sizeof(size_t));
    if (!v2p) { fprintf(stderr, "oom v2p\n"); exit(1); }
    for (size_t p = 0; p < n_pages; ++p) v2p[p] = p;
    for (uint32_t i = 0; i < pf->num_entries; ++i) {
        const PteEntry *e = &pf->entries[i];
        if (e->layer_slot != layer_slot || e->tensor_kind != tensor_kind) continue;
        if (e->page_a >= n_pages || e->page_b >= n_pages) { fprintf(stderr, "swap OOB\n"); free(v2p); exit(1); }
        size_t tmp = v2p[e->page_a];
        v2p[e->page_a] = v2p[e->page_b];
        v2p[e->page_b] = tmp;
    }
    int remaps = 0;
    for (size_t p = 0; p < n_pages; ++p) {
        if (v2p[p] == p) continue;
        off_t dst_off = (off_t)p * (off_t)page_bytes;
        off_t src_off = slot_off + (off_t)v2p[p] * (off_t)page_bytes;
        if (mmap(base + dst_off, page_bytes, PROT_READ, MAP_FIXED | MAP_SHARED, fd, src_off) == MAP_FAILED) {
            perror("mmap swap");
            free(v2p);
            exit(1);
        }
        remaps += 1;
    }
    free(v2p);
    return remaps;
}

static void apply_swaps_memcpy(uint8_t *dst, const uint8_t *src, size_t total_bytes, size_t n_pages, uint32_t page_bytes, const PteFile *pf, uint16_t layer_slot, uint8_t tensor_kind) {
    memcpy(dst, src, total_bytes);
    uint8_t *tmp = (uint8_t *)malloc(page_bytes);
    if (!tmp) { fprintf(stderr, "oom copy tmp\n"); exit(1); }
    for (uint32_t i = 0; i < pf->num_entries; ++i) {
        const PteEntry *e = &pf->entries[i];
        if (e->layer_slot != layer_slot || e->tensor_kind != tensor_kind) continue;
        if (e->page_a >= n_pages || e->page_b >= n_pages) { fprintf(stderr, "copy OOB\n"); free(tmp); exit(1); }
        size_t sa = (size_t)e->page_a * page_bytes;
        size_t sb = (size_t)e->page_b * page_bytes;
        memcpy(tmp, dst + sa, page_bytes);
        memcpy(dst + sa, dst + sb, page_bytes);
        memcpy(dst + sb, tmp, page_bytes);
    }
    free(tmp);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static double bench_gemv_ms(const uint16_t *w, const float *x, float *y, size_t rows, size_t cols, int iters) {
    double best = 1e30;
    for (int it = 0; it < iters; ++it) {
        double t0 = now_ms();
        for (size_t r = 0; r < rows; ++r) {
            float acc = 0.0f;
            const uint16_t *wr = w + r * cols;
            for (size_t c = 0; c < cols; ++c) acc += bf16_to_f32(wr[c]) * x[c];
            y[r] = acc;
        }
        double dt = now_ms() - t0;
        if (dt < best) best = dt;
    }
    return best;
}

#ifdef __linux__
static void read_smaps_kv(long *rss, long *pss, long *shared_clean, long *private_dirty) {
    *rss = *pss = *shared_clean = *private_dirty = -1;
    FILE *fp = fopen("/proc/self/smaps_rollup", "r");
    if (!fp) return;
    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        long v = 0;
        if (sscanf(line, "Rss: %ld kB", &v) == 1) *rss = v;
        else if (sscanf(line, "Pss: %ld kB", &v) == 1) *pss = v;
        else if (sscanf(line, "Shared_Clean: %ld kB", &v) == 1) *shared_clean = v;
        else if (sscanf(line, "Private_Dirty: %ld kB", &v) == 1) *private_dirty = v;
    }
    fclose(fp);
}
#endif

static int write_synthetic_backing(const char *path, size_t rows, size_t cols) {
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { perror("open syn"); return -1; }
    size_t total = rows * cols * 2;
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) { fprintf(stderr, "oom syn backing\n"); close(fd); return -1; }
    uint64_t state = 0x123456789abcdef0ULL;
    for (size_t i = 0; i < total; ++i) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        buf[i] = (uint8_t)(state >> 56);
    }
    /* Set exponent bytes benign so GEMV stays finite */
    for (size_t i = 0; i < total; i += 2) {
        buf[i + 1] = (uint8_t)(0x3c | (buf[i + 1] & 0x80));
    }
    ssize_t w = write(fd, buf, total);
    free(buf);
    close(fd);
    chmod(path, 0444);
    return (w == (ssize_t)total) ? 0 : -1;
}

static uint8_t *make_synthetic_pte(const char *path, uint32_t page_bytes, size_t n_pages, uint32_t swaps) {
    size_t sz = 32 + (size_t)swaps * 8;
    uint8_t *buf = (uint8_t *)calloc(1, sz);
    if (!buf) { fprintf(stderr, "oom syn pte\n"); exit(1); }
    memcpy(buf, "PTEADPT1", 8);
    uint32_t ver = 1, mode = 1, h = 4096, inter = 12288;
    memcpy(buf + 8, &ver, 4);
    memcpy(buf + 12, &mode, 4);
    memcpy(buf + 16, &page_bytes, 4);
    memcpy(buf + 20, &swaps, 4);
    memcpy(buf + 24, &h, 4);
    memcpy(buf + 28, &inter, 4);
    for (uint32_t i = 0; i < swaps; ++i) {
        uint16_t ls = 0, pa = (uint16_t)(i * 2 % n_pages), pb = (uint16_t)((i * 2 + 1) % n_pages);
        uint8_t tk = 0, fl = 0;
        memcpy(buf + 32 + i * 8, &ls, 2);
        buf[32 + i * 8 + 2] = tk;
        buf[32 + i * 8 + 3] = fl;
        memcpy(buf + 32 + i * 8 + 4, &pa, 2);
        memcpy(buf + 32 + i * 8 + 6, &pb, 2);
    }
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { perror("open syn pte"); exit(1); }
    if (write(fd, buf, sz) != (ssize_t)sz) { perror("write syn pte"); exit(1); }
    close(fd);
    return buf;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static int run_multi_layer_proof(long os_page, size_t n_layers, const char *pte_a_path, size_t override_rows, size_t override_cols) {
    if (n_layers == 0 || n_layers > 256) {
        fprintf(stderr, "ERROR: n_layers must be in 1..256\n");
        return 2;
    }
    PteFile pte_a = load_pte(pte_a_path);
    if ((long)pte_a.page_bytes != os_page) {
        fprintf(stderr, "ERROR: adapter page_bytes (%u) != OS page size (%ld)\n", pte_a.page_bytes, os_page);
        free(pte_a.entries);
        return 3;
    }
    size_t rows = override_rows > 0 ? override_rows : (size_t)pte_a.intermediate_size;
    size_t cols = override_cols > 0 ? override_cols : (size_t)pte_a.hidden_size;
    size_t layer_bytes = rows * cols * 2;
    if (layer_bytes == 0 || os_page <= 0 || (layer_bytes % (size_t)os_page) != 0) {
        fprintf(stderr, "ERROR: layer_bytes %zu must be positive multiple of OS page size %ld\n", layer_bytes, os_page);
        free(pte_a.entries);
        return 3;
    }
    size_t total_bytes = layer_bytes * n_layers;
    size_t n_pages = layer_bytes / (size_t)os_page;

    char ml_backing[128];
    snprintf(ml_backing, sizeof(ml_backing), "/tmp/pte_ml_backing_%ld.bin", (long)getpid());
    int wfd = open(ml_backing, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (wfd < 0) { perror("open ml backing"); free(pte_a.entries); return 1; }
    uint8_t *chunk = (uint8_t *)malloc(layer_bytes);
    if (!chunk) { fprintf(stderr, "oom ml chunk\n"); close(wfd); unlink(ml_backing); free(pte_a.entries); return 1; }
    uint64_t state = 0x123456789abcdef0ULL;
    for (size_t l = 0; l < n_layers; ++l) {
        for (size_t i = 0; i < layer_bytes; ++i) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            chunk[i] = (uint8_t)(state >> 56);
        }
        for (size_t i = 0; i < layer_bytes; i += 2) {
            chunk[i + 1] = (uint8_t)(0x3c | (chunk[i + 1] & 0x80));
        }
        size_t off = 0;
        while (off < layer_bytes) {
            ssize_t w = write(wfd, chunk + off, layer_bytes - off);
            if (w < 0) {
                if (errno == EINTR) continue;
                perror("write ml backing");
                free(chunk); close(wfd); unlink(ml_backing); free(pte_a.entries); return 1;
            }
            off += (size_t)w;
        }
    }
    free(chunk);
    close(wfd);
    chmod(ml_backing, 0444);

    char sha_before[65], sha_after[65];
    sha256_file_hex(ml_backing, sha_before);

    int fd = open(ml_backing, O_RDONLY);
    if (fd < 0) { perror("open ml backing ro"); unlink(ml_backing); free(pte_a.entries); return 1; }

    uint8_t **map_base = (uint8_t **)calloc(n_layers, sizeof(uint8_t *));
    uint8_t **map_a = (uint8_t **)calloc(n_layers, sizeof(uint8_t *));
    int *remaps_per_layer = (int *)calloc(n_layers, sizeof(int));
    size_t *mism_per_layer = (size_t *)calloc(n_layers, sizeof(size_t));
    size_t *changed_per_layer = (size_t *)calloc(n_layers, sizeof(size_t));
    if (!map_base || !map_a || !remaps_per_layer || !mism_per_layer || !changed_per_layer) {
        fprintf(stderr, "oom ml arrays\n");
        exit(1);
    }

    for (size_t l = 0; l < n_layers; ++l) {
        off_t slot_off = (off_t)l * (off_t)layer_bytes;
        map_base[l] = (uint8_t *)mmap(NULL, layer_bytes, PROT_READ, MAP_SHARED, fd, slot_off);
        map_a[l] = (uint8_t *)mmap(NULL, layer_bytes, PROT_READ, MAP_SHARED, fd, slot_off);
        if (map_base[l] == MAP_FAILED || map_a[l] == MAP_FAILED) {
            perror("mmap ml init");
            exit(1);
        }
    }

    /* Warmup + initial apply for parity verification */
    size_t total_remaps = 0;
    size_t total_entries = 0;
    double t_first = now_ms();
    for (size_t l = 0; l < n_layers; ++l) {
        off_t slot_off = (off_t)l * (off_t)layer_bytes;
        int r = apply_swaps_mmap(map_a[l], fd, slot_off, n_pages, (uint32_t)os_page, &pte_a, (uint16_t)l, 0);
        remaps_per_layer[l] = r;
        total_remaps += (size_t)r;
        for (uint32_t i = 0; i < pte_a.num_entries; ++i) {
            if (pte_a.entries[i].layer_slot == (uint16_t)l && pte_a.entries[i].tensor_kind == 0) total_entries++;
        }
    }
    double first_attach_ms = now_ms() - t_first;

    /* Bitwise parity vs memcpy + changed row counts on every layer */
    uint8_t *copy_buf = (uint8_t *)malloc(layer_bytes);
    if (!copy_buf) { fprintf(stderr, "oom ml copy_buf\n"); exit(1); }
    size_t row_bytes = cols * 2;
    size_t total_mism = 0, total_changed_rows = 0;
    for (size_t l = 0; l < n_layers; ++l) {
        apply_swaps_memcpy(copy_buf, map_base[l], layer_bytes, n_pages, (uint32_t)os_page, &pte_a, (uint16_t)l, 0);
        size_t mism = 0;
        for (size_t i = 0; i < layer_bytes; ++i) {
            if (map_a[l][i] != copy_buf[i]) mism++;
        }
        mism_per_layer[l] = mism;
        total_mism += mism;
        size_t chg = 0;
        for (size_t r = 0; r < rows; ++r) {
            if (memcmp(map_a[l] + r * row_bytes, map_base[l] + r * row_bytes, row_bytes) != 0) chg++;
        }
        changed_per_layer[l] = chg;
        total_changed_rows += chg;
    }
    free(copy_buf);

    /* Timed multi-layer hot-switch cycles (5 iterations: restore base + apply all n_layers) */
    const int n_iters = 5;
    double restore_ts[5], attach_ts[5], round_trip_ts[5];
    for (int it = 0; it < n_iters; ++it) {
        double t0 = now_ms();
        for (size_t l = 0; l < n_layers; ++l) {
            off_t slot_off = (off_t)l * (off_t)layer_bytes;
            if (mmap(map_a[l], layer_bytes, PROT_READ, MAP_FIXED | MAP_SHARED, fd, slot_off) == MAP_FAILED) {
                perror("ml restore");
                exit(1);
            }
        }
        double t1 = now_ms();
        for (size_t l = 0; l < n_layers; ++l) {
            off_t slot_off = (off_t)l * (off_t)layer_bytes;
            (void)apply_swaps_mmap(map_a[l], fd, slot_off, n_pages, (uint32_t)os_page, &pte_a, (uint16_t)l, 0);
        }
        double t2 = now_ms();
        restore_ts[it] = t1 - t0;
        attach_ts[it] = t2 - t1;
        round_trip_ts[it] = t2 - t0;
    }
    qsort(restore_ts, (size_t)n_iters, sizeof(double), cmp_double);
    qsort(attach_ts, (size_t)n_iters, sizeof(double), cmp_double);
    qsort(round_trip_ts, (size_t)n_iters, sizeof(double), cmp_double);

    sha256_file_hex(ml_backing, sha_after);
    int sha_ok = (strcmp(sha_before, sha_after) == 0);

    printf("{\n");
#ifdef __APPLE__
    printf("  \"os\": \"darwin\",\n");
#elif defined(__linux__)
    printf("  \"os\": \"linux\",\n");
#else
    printf("  \"os\": \"posix\",\n");
#endif
    printf("  \"mode\": \"multi_layer\",\n");
    printf("  \"os_page_bytes\": %ld,\n", os_page);
    printf("  \"n_layers\": %zu,\n", n_layers);
    printf("  \"rows_per_layer\": %zu,\n", rows);
    printf("  \"cols_per_layer\": %zu,\n", cols);
    printf("  \"layer_bytes\": %zu,\n", layer_bytes);
    printf("  \"total_backing_bytes\": %zu,\n", total_bytes);
    printf("  \"pages_per_layer\": %zu,\n", n_pages);
    printf("  \"pte_file_entries_total\": %u,\n", pte_a.num_entries);
    printf("  \"pte_entries_applied\": %zu,\n", total_entries);
    printf("  \"total_remaps\": %zu,\n", total_remaps);
    printf("  \"total_changed_rows\": %zu,\n", total_changed_rows);
    printf("  \"total_bitwise_mismatches\": %zu,\n", total_mism);
    printf("  \"first_attach_all_layers_ms\": %.3f,\n", first_attach_ms);
    printf("  \"median_attach_all_layers_ms\": %.3f,\n", attach_ts[n_iters / 2]);
    printf("  \"median_restore_all_layers_ms\": %.3f,\n", restore_ts[n_iters / 2]);
    printf("  \"median_hot_switch_all_layers_ms\": %.3f,\n", round_trip_ts[n_iters / 2]);
    printf("  \"remaps_per_layer\": [");
    for (size_t l = 0; l < n_layers; ++l) printf("%s%d", l ? ", " : "", remaps_per_layer[l]);
    printf("],\n");
    printf("  \"changed_rows_per_layer\": [");
    for (size_t l = 0; l < n_layers; ++l) printf("%s%zu", l ? ", " : "", changed_per_layer[l]);
    printf("],\n");
    printf("  \"bitwise_mismatches_per_layer\": [");
    for (size_t l = 0; l < n_layers; ++l) printf("%s%zu", l ? ", " : "", mism_per_layer[l]);
    printf("],\n");
    printf("  \"sha256_before\": \"%s\",\n", sha_before);
    printf("  \"sha256_after\": \"%s\",\n", sha_after);
    printf("  \"sha256_unchanged\": %s,\n", sha_ok ? "true" : "false");
    printf("  \"backing_note\": \"synthetic_0444_bf16_backing_all_real_adapter_entries\"\n");
    printf("}\n");

    for (size_t l = 0; l < n_layers; ++l) {
        munmap(map_base[l], layer_bytes);
        munmap(map_a[l], layer_bytes);
    }
    free(map_base); free(map_a);
    free(remaps_per_layer); free(mism_per_layer); free(changed_per_layer);
    free(pte_a.entries);
    close(fd);
    chmod(ml_backing, 0644);
    unlink(ml_backing);
    return (sha_ok && total_mism == 0) ? 0 : 4;
}

int main(int argc, char **argv) {
    long os_page = sysconf(_SC_PAGESIZE);
    if (argc >= 4 && strcmp(argv[1], "--multi-layer") == 0) {
        size_t n_layers = (size_t)strtoul(argv[2], NULL, 10);
        size_t ov_rows = (argc >= 6) ? (size_t)strtoul(argv[4], NULL, 10) : 0;
        size_t ov_cols = (argc >= 6) ? (size_t)strtoul(argv[5], NULL, 10) : 0;
        return run_multi_layer_proof(os_page, n_layers, argv[3], ov_rows, ov_cols);
    }
    int synthetic = 0;
    const char *file_path = NULL;
    const char *pte_a_path = NULL;
    const char *pte_b_path = NULL;
    size_t rows = 12288, cols = 4096;
    uint16_t layer_slot = 0;
    uint8_t tensor_kind = 0;
    char syn_backing[] = "/tmp/pte_syn_backing.bin";
    char syn_a[] = "/tmp/pte_syn_a.pte";
    char syn_b[] = "/tmp/pte_syn_b.pte";

    if (argc >= 4 && strcmp(argv[1], "--synthetic") == 0) {
        synthetic = 1;
        rows = (size_t)strtoul(argv[2], NULL, 10);
        cols = (size_t)strtoul(argv[3], NULL, 10);
        if (write_synthetic_backing(syn_backing, rows, cols) != 0) return 1;
        size_t total = rows * cols * 2;
        size_t n_pages = total / (size_t)os_page;
        uint32_t n_swaps = (uint32_t)(n_pages >= 8 ? n_pages / 4 : 1);
        free(make_synthetic_pte(syn_a, (uint32_t)os_page, n_pages, n_swaps));
        free(make_synthetic_pte(syn_b, (uint32_t)os_page, n_pages, n_swaps > 2 ? n_swaps - 2 : n_swaps));
        file_path = syn_backing;
        pte_a_path = syn_a;
        pte_b_path = syn_b;
    } else if (argc >= 5 && strcmp(argv[1], "--file") == 0) {
        file_path = argv[2];
        pte_a_path = argv[3];
        pte_b_path = argv[4];
        if (argc >= 6) rows = (size_t)strtoul(argv[5], NULL, 10);
        if (argc >= 7) cols = (size_t)strtoul(argv[6], NULL, 10);
        if (argc >= 8) layer_slot = (uint16_t)strtoul(argv[7], NULL, 10);
    } else {
        fprintf(stderr, "Usage: %s --synthetic <rows> <cols> | --file <backing.bin> <a.pte> <b.pte> [rows] [cols] [layer_slot] | --multi-layer <n_layers> <a.pte> [rows cols]\n", argv[0]);
        return 2;
    }

    PteFile pte_a = load_pte(pte_a_path);
    PteFile pte_b = load_pte(pte_b_path);
    if ((long)pte_a.page_bytes != os_page || (long)pte_b.page_bytes != os_page) {
        fprintf(stderr, "ERROR: adapter page_bytes (%u, %u) != OS page size (%ld)\n", pte_a.page_bytes, pte_b.page_bytes, os_page);
        return 3;
    }

    char sha_before[65], sha_after[65];
    sha256_file_hex(file_path, sha_before);

    int fd = open(file_path, O_RDONLY);
    if (fd < 0) { perror("open backing"); return 1; }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat backing"); close(fd); return 1; }
    if (st.st_size <= 0 || os_page <= 0 || ((size_t)st.st_size % (size_t)os_page) != 0) {
        fprintf(stderr, "ERROR: backing size %lld must be positive multiple of OS page size %ld\n",
                (long long)st.st_size, os_page);
        close(fd);
        return 3;
    }
    size_t total = (size_t)st.st_size;
    size_t n_pages = total / (size_t)os_page;

    uint8_t *map_base = (uint8_t *)mmap(NULL, total, PROT_READ, MAP_SHARED, fd, 0);
    uint8_t *map_a    = (uint8_t *)mmap(NULL, total, PROT_READ, MAP_SHARED, fd, 0);
    uint8_t *map_b    = (uint8_t *)mmap(NULL, total, PROT_READ, MAP_SHARED, fd, 0);
    if (map_base == MAP_FAILED || map_a == MAP_FAILED || map_b == MAP_FAILED) { perror("mmap init"); close(fd); return 1; }

    double t0 = now_ms();
    int remaps_a = apply_swaps_mmap(map_a, fd, 0, n_pages, (uint32_t)os_page, &pte_a, layer_slot, tensor_kind);
    double attach_a_ms = now_ms() - t0;

    t0 = now_ms();
    int remaps_b = apply_swaps_mmap(map_b, fd, 0, n_pages, (uint32_t)os_page, &pte_b, layer_slot, tensor_kind);
    double attach_b_ms = now_ms() - t0;

    /* Live in-place hot-switch A -> B -> Base */
    uint8_t *map_sw = (uint8_t *)mmap(NULL, total, PROT_READ, MAP_SHARED, fd, 0);
    if (map_sw == MAP_FAILED) { perror("mmap map_sw"); return 1; }
    apply_swaps_mmap(map_sw, fd, 0, n_pages, (uint32_t)os_page, &pte_a, layer_slot, tensor_kind);
    t0 = now_ms();
    if (mmap(map_sw, total, PROT_READ, MAP_FIXED | MAP_SHARED, fd, 0) == MAP_FAILED) { perror("restore"); return 1; }
    apply_swaps_mmap(map_sw, fd, 0, n_pages, (uint32_t)os_page, &pte_b, layer_slot, tensor_kind);
    double hot_switch_ms = now_ms() - t0;

    /* Exact bitwise parity vs explicit memcpy */
    uint8_t *copy_a = (uint8_t *)malloc(total);
    uint8_t *copy_b = (uint8_t *)malloc(total);
    if (!copy_a || !copy_b) { fprintf(stderr, "oom copy buffers\n"); return 1; }
    apply_swaps_memcpy(copy_a, map_base, total, n_pages, (uint32_t)os_page, &pte_a, layer_slot, tensor_kind);
    apply_swaps_memcpy(copy_b, map_base, total, n_pages, (uint32_t)os_page, &pte_b, layer_slot, tensor_kind);
    size_t mism_a = 0, mism_b = 0;
    for (size_t i = 0; i < total; ++i) {
        if (map_a[i] != copy_a[i]) mism_a++;
        if (map_b[i] != copy_b[i]) mism_b++;
    }

    /* Count changed rows vs base */
    size_t row_bytes = cols * 2;
    size_t changed_a = 0, changed_b = 0;
    if (rows * row_bytes == total) {
        for (size_t r = 0; r < rows; ++r) {
            if (memcmp(map_a + r * row_bytes, map_base + r * row_bytes, row_bytes) != 0) changed_a++;
            if (memcmp(map_b + r * row_bytes, map_base + r * row_bytes, row_bytes) != 0) changed_b++;
        }
    }

    /* Lightweight BF16 GEMV benchmark (first min(rows, 512) rows so portable C finishes fast) */
    size_t b_rows = rows < 512 ? rows : 512;
    float *x = (float *)malloc(cols * sizeof(float));
    float *y = (float *)malloc(b_rows * sizeof(float));
    if (!x || !y) { fprintf(stderr, "oom gemv\n"); return 1; }
    for (size_t c = 0; c < cols; ++c) x[c] = (float)(c % 17) * 0.01f - 0.08f;
    double gemv_base = bench_gemv_ms((const uint16_t *)map_base, x, y, b_rows, cols, 3);
    double gemv_mmu_a = bench_gemv_ms((const uint16_t *)map_a, x, y, b_rows, cols, 3);
    double gemv_copy_a = bench_gemv_ms((const uint16_t *)copy_a, x, y, b_rows, cols, 3);
    free(x); free(y);

    sha256_file_hex(file_path, sha_after);
    int sha_ok = (strcmp(sha_before, sha_after) == 0);

    long p_rss = -1, p_pss = -1, p_sc = -1, p_pd = -1;
#ifdef __linux__
    /* Touch all pages so smaps_rollup reflects active mappings */
    volatile uint8_t sink = 0;
    for (size_t i = 0; i < total; i += (size_t)os_page) {
        sink ^= map_base[i] ^ map_a[i] ^ map_b[i];
    }
    (void)sink;
    read_smaps_kv(&p_rss, &p_pss, &p_sc, &p_pd);
#endif

    printf("{\n");
#ifdef __APPLE__
    printf("  \"os\": \"darwin\",\n");
#elif defined(__linux__)
    printf("  \"os\": \"linux\",\n");
#else
    printf("  \"os\": \"posix\",\n");
#endif
    printf("  \"os_page_bytes\": %ld,\n", os_page);
    printf("  \"backing_bytes\": %zu,\n", total);
    printf("  \"rows\": %zu,\n", rows);
    printf("  \"cols\": %zu,\n", cols);
    printf("  \"pages_per_layer\": %zu,\n", n_pages);
    printf("  \"layer_slot\": %u,\n", (unsigned)layer_slot);
    printf("  \"remaps_a\": %d,\n", remaps_a);
    printf("  \"remaps_b\": %d,\n", remaps_b);
    printf("  \"attach_a_ms\": %.3f,\n", attach_a_ms);
    printf("  \"attach_b_ms\": %.3f,\n", attach_b_ms);
    printf("  \"hot_switch_ms\": %.3f,\n", hot_switch_ms);
    printf("  \"bitwise_mismatches_a\": %zu,\n", mism_a);
    printf("  \"bitwise_mismatches_b\": %zu,\n", mism_b);
    printf("  \"changed_rows_a\": %zu,\n", changed_a);
    printf("  \"changed_rows_b\": %zu,\n", changed_b);
    printf("  \"gemv_bench_rows\": %zu,\n", b_rows);
    printf("  \"gemv_base_ms\": %.3f,\n", gemv_base);
    printf("  \"gemv_mmu_a_ms\": %.3f,\n", gemv_mmu_a);
    printf("  \"gemv_copy_a_ms\": %.3f,\n", gemv_copy_a);
    printf("  \"sha256_before\": \"%s\",\n", sha_before);
    printf("  \"sha256_after\": \"%s\",\n", sha_after);
    printf("  \"sha256_unchanged\": %s,\n", sha_ok ? "true" : "false");
    printf("  \"smaps_rollup_kb\": {\"rss\": %ld, \"pss\": %ld, \"shared_clean\": %ld, \"private_dirty\": %ld}\n", p_rss, p_pss, p_sc, p_pd);
    printf("}\n");

    free(copy_a); free(copy_b);
    free(pte_a.entries); free(pte_b.entries);
    munmap(map_base, total); munmap(map_a, total); munmap(map_b, total); munmap(map_sw, total);
    close(fd);
    if (synthetic) {
        unlink(syn_backing); unlink(syn_a); unlink(syn_b);
    }
    return (sha_ok && mism_a == 0 && mism_b == 0) ? 0 : 4;
}
