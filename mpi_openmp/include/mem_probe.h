/*
 * mem_probe.h -- Instrumentation memoire pour l'approche hybride MPI+OpenMP
 * -------------------------------------------------------------------------
 * Mesure deux choses distinctes :
 *   1) le pic d'allocation tas (compteur explicite, via mem_alloc/mem_free) ;
 *   2) le RSS courant et le RSS pic du processus (noyau : task_info sur macOS,
 *      /proc/self/status sur Linux, getrusage partout).
 *
 * But : prouver chiffres en main que la nouvelle implementation tient en
 * quelques Mo par rang la ou l'ancienne exigeait une pile de 512 Mo et
 * plusieurs centaines de Mo de RSS.
 */
#ifndef MEM_PROBE_H
#define MEM_PROBE_H

#include <stdio.h>
#include <stddef.h>

typedef struct MemTracker {
    size_t heap_current;  /* octets vivants                    */
    size_t heap_peak;     /* plus haut niveau atteint          */
    size_t heap_total;    /* octets cumules (pression totale)  */
    long   nb_allocs;     /* nombre d'allocations              */
    long   nb_frees;      /* nombre de liberations             */
} MemTracker;

/* Remet le compteur a zero (a appeler une fois au demarrage). */
void mem_tracker_init(void);

/* Allocateur instrumente (header interne, alignement max_align_t). */
void *mem_alloc(size_t size, const char *what);
void *mem_calloc(size_t nb, size_t size, const char *what);
void *mem_realloc(void *ptr, size_t old_size, size_t new_size, const char *what);
void  mem_free(void *ptr, size_t size);

size_t mem_heap_current(void);
size_t mem_heap_peak(void);
size_t mem_heap_total(void);

/* RSS du processus en octets. */
size_t mem_rss_current(void);
size_t mem_rss_peak(void);

/* Affiche une ligne "label : RSS courant, RSS pic, tas pic". */
void mem_report(const char *label, FILE *out);

/* Chaine lisible : "12.3 Mo" (buffer statique tournant). */
const char *mem_human(double bytes);

#endif /* MEM_PROBE_H */
