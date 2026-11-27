#include <Python.h>
#include <ATen/dlpack.h>
#include <stddef.h>
#include <pthread.h>
#include <stdlib.h>
typedef struct DLManagedTensorVersioned DLManagedTensorVersioned;

typedef struct { void *ptr; int versioned; } Release;
static void *release_tensor(void *arg) {
    Release *r = arg;
    if (r->versioned) {
        DLManagedTensorVersioned *p = r->ptr;
        p->deleter(p);
    } else {
        DLManagedTensor *p = r->ptr;
        p->deleter(p);
    }
    return NULL;
}
static PyObject *consume(PyObject *self, PyObject *args) {
    PyObject *capsule;
    int versioned;
    if (!PyArg_ParseTuple(args, "Op", &capsule, &versioned)) return NULL;
    const char *name = versioned ? "dltensor_versioned" : "dltensor";
    void *ptr = PyCapsule_GetPointer(capsule, name);
    if (!ptr) return NULL;
    DLTensor *t = versioned ? &((DLManagedTensorVersioned *)ptr)->dl_tensor
                            : &((DLManagedTensor *)ptr)->dl_tensor;
    if (t->device.device_type != kDLCPU || t->device.device_id != 0 ||
        t->ndim != 1 || t->dtype.code != kDLInt || t->dtype.bits != 32 ||
        t->dtype.lanes != 1 || t->strides[0] != 1 || t->byte_offset != 0 ||
        (t->shape[0] == 0 && t->data != NULL)) {
        PyErr_SetString(PyExc_AssertionError, "C header metadata mismatch"); return NULL;
    }
    if (versioned) {
        DLManagedTensorVersioned *p = ptr;
        if (p->version.major != 1 || p->version.minor != 0 || p->flags != 0) {
            PyErr_SetString(PyExc_AssertionError, "version/flags mismatch"); return NULL;
        }
    }
    PyObject *values = PyList_New(t->shape[0]);
    if (!values) return NULL;
    for (int64_t i = 0; i < t->shape[0]; ++i) {
        PyObject *v = PyLong_FromLong(((int32_t *)t->data)[i]);
        if (!v) { Py_DECREF(values); return NULL; }
        PyList_SET_ITEM(values, i, v);
    }
    if (PyCapsule_SetName(capsule, versioned ? "used_dltensor_versioned" : "used_dltensor") < 0) {
        Py_DECREF(values); return NULL;
    }
    Release r = {ptr, versioned};
    pthread_t thread;
    if (pthread_create(&thread, NULL, release_tensor, &r)) {
        release_tensor(&r); Py_DECREF(values);
        return PyErr_SetFromErrno(PyExc_OSError);
    }
    Py_BEGIN_ALLOW_THREADS
    pthread_join(thread, NULL);
    Py_END_ALLOW_THREADS
    return values;
}
#define FIELD(T,F) #T "." #F, (unsigned long long)offsetof(T,F)
#define SIZE(T) #T, (unsigned long long)sizeof(T)
static PyObject *layout(PyObject *self, PyObject *args) {
    return Py_BuildValue("{sK,sK,sK,sK,sK,sK,sK,sK,sK,sK,sK,sK,sK,sK,sK,sK}",
        SIZE(DLDevice), SIZE(DLDataType), SIZE(DLTensor), SIZE(DLManagedTensor),
        SIZE(DLManagedTensorVersioned), FIELD(DLTensor,data), FIELD(DLTensor,device),
        FIELD(DLTensor,ndim), FIELD(DLTensor,dtype), FIELD(DLTensor,shape),
        FIELD(DLTensor,strides), FIELD(DLTensor,byte_offset),
        FIELD(DLManagedTensorVersioned,manager_ctx), FIELD(DLManagedTensorVersioned,deleter),
        FIELD(DLManagedTensorVersioned,flags), FIELD(DLManagedTensorVersioned,dl_tensor));
}
static PyMethodDef methods[] = {{"consume", consume, METH_VARARGS, NULL},
                               {"layout", layout, METH_NOARGS, NULL}, {NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "dlpack_consumer", NULL, -1, methods};
PyMODINIT_FUNC PyInit_dlpack_consumer(void) { return PyModule_Create(&module); }
