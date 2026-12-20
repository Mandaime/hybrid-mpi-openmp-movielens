#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <sys/resource.h>

#include "mem_probe.h"

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/task_info.h>
#define HAVE_MACH_TASK_INFO 1
#else
#define HAVE_MACH_TASK_INFO 0
#endif

/* ------------------------------------------------------------------ */
/*  Etat global                                                       */
/* ------------------------------------------------------------------ */

static MemTracker g_tracker = {0, 0, 0, 0, 0};

/* En-tete place juste avant chaque bloc alloue : permet de connaitre la
 * taille exacte lors du mem_free et de mettre a jour le compteur.
 * Taille arrondie a 16 octets pour conserver l'alignement maximal. */
typedef struct BlkHdr {
    size_t size;
    size_t magic;
} BlkHdr;

#define BLK_MAGIC 0x4D454D50UL            /* "MEMP" */
#define HDR_SIZE ((sizeof(BlkHdr) + 15u) & ~(size_t)15u)

void mem_tracker_init(void)
{
    memset(&g_tracker, 0, sizeof(g_tracker));
}

static void track_alloc(size_t size)
{
    g_tracker.heap_current += size;
    g_tracker.heap_total   += size;
    g_tracker.nb_allocs    += 1;
    if (g_tracker.heap_current > g_tracker.heap_peak) {
        g_tracker.heap_peak = g_tracker.heap_current;
    }
}

static void track_free(size_t size)
{
    if (size <= g_tracker.heap_current) {
        g_tracker.heap_current -= size;
    } else {
        g_tracker.heap_current = 0;
    }
    g_tracker.nb_frees += 1;
}

void *mem_alloc(size_t size, const char *what)
{
    unsigned char *raw;
    BlkHdr *hdr;
    (void)what;

    if (size == 0) {
        size = 1;
    }
    raw = (unsigned char *)malloc(size + HDR_SIZE);
    if (raw == NULL) {
        fprintf(stderr, "mem_alloc: echec pour %s (%zu octets)\n",
                what ? what : "?", size);
        exit(EXIT_FAILURE);
    }
    hdr = (BlkHdr *)raw;
    hdr->size  = size;
    hdr->magic = BLK_MAGIC;
    track_alloc(size);
    return (void *)(raw + HDR_SIZE);
}

void *mem_calloc(size_t nb, size_t size, const char *what)
{
    void *p;
    size_t total = nb * size;

    if (nb != 0 && total / nb != size) {
        fprintf(stderr, "mem_calloc: depassement de taille (%s)\n",
                what ? what : "?");
        exit(EXIT_FAILURE);
    }
    p = mem_alloc(total, what);
    memset(p, 0, total);
    return p;
}

void *mem_realloc(void *ptr, size_t old_size, size_t new_size, const char *what)
{
    void *p;

    if (ptr == NULL) {
        return mem_alloc(new_size, what);
    }
    mem_free(ptr, old_size);
    p = mem_alloc(new_size, what);
    return p;
}

void mem_free(void *ptr, size_t size)
{
    unsigned char *raw;
    BlkHdr *hdr;

    if (ptr == NULL) {
        return;
    }
    raw = (unsigned char *)ptr - HDR_SIZE;
    hdr = (BlkHdr *)raw;
    if (hdr->magic == BLK_MAGIC) {
        track_free(hdr->size);
        hdr->magic = 0;
    } else {
        /* Bloc non alloue par mem_alloc : on se rabat sur la taille
         * annoncee par l'appelant pour ne pas fausser les compteurs. */
        track_free(size);
    }
    free(raw);
}

size_t mem_heap_current(void) { return g_tracker.heap_current; }
size_t mem_heap_peak(void)    { return g_tracker.heap_peak; }
size_t mem_heap_total(void)   { return g_tracker.heap_total; }

/* ------------------------------------------------------------------ */
/*  RSS                                                               */
/* ------------------------------------------------------------------ */

size_t mem_rss_current(void)
{
#if HAVE_MACH_TASK_INFO
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;

    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  (task_info_t)&info, &count) == KERN_SUCCESS) {
        return (size_t)info.resident_size;
    }
    return 0;
#elif defined(__linux__)
    {
        FILE *f = fopen("/proc/self/status", "rt");
        char line[256];
        size_t rss = 0;
        if (f == NULL) {
            return 0;
        }
        while (fgets(line, sizeof(line), f) != NULL) {
            if (strncmp(line, "VmRSS:", 6) == 0) {
                unsigned long kb = 0;
                if (sscanf(line + 6, "%lu", &kb) == 1) {
                    rss = (size_t)kb * 1024u;
                }
                break;
            }
        }
        fclose(f);
        return rss;
    }
#else
    return 0;
#endif
}

size_t mem_rss_peak(void)
{
    struct rusage ru;

    if (getrusage(RUSAGE_SELF, &ru) != 0) {
        return 0;
    }
#if defined(__APPLE__)
    /* macOS : ru_maxrss est deja en octets. */
    return (size_t)ru.ru_maxrss;
#else
    /* Linux : ru_maxrss est en kilo-octets. */
    return (size_t)ru.ru_maxrss * 1024u;
#endif
}

/* ------------------------------------------------------------------ */
/*  Affichage                                                         */
/* ------------------------------------------------------------------ */

const char *mem_human(double bytes)
{
    static char buffers[4][32];
    static int index = 0;
    char *b = buffers[index];
    double v = bytes;

    index = (index + 1) & 3;   /* buffer tournant : sur d'un seul thread */

    if (v < 0.0) {
        v = 0.0;
    }
    if (v < 1024.0) {
        snprintf(b, 32, "%.0f o", v);
    } else if (v < 1024.0 * 1024.0) {
        snprintf(b, 32, "%.1f Ko", v / 1024.0);
    } else if (v < 1024.0 * 1024.0 * 1024.0) {
        snprintf(b, 32, "%.2f Mo", v / (1024.0 * 1024.0));
    } else {
        snprintf(b, 32, "%.2f Go", v / (1024.0 * 1024.0 * 1024.0));
    }
    return b;
}

void mem_report(const char *label, FILE *out)
{
    if (out == NULL) {
        out = stdout;
    }
    fprintf(out, "  [memoire] %-28s RSS courant=%8s  RSS pic=%8s  tas pic=%8s\n",
            label,
            mem_human((double)mem_rss_current()),
            mem_human((double)mem_rss_peak()),
            mem_human((double)mem_heap_peak()));
}
