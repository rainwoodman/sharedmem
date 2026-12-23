"""
    Easier parallel programming on shared memory computers.

    The source code is at http://github.com/rainwoodman/sharedmem .

    .. contents:: Topics
        :local:

    Programming Model
    -----------------
    :py:class:`MapReduce` provides the equivalent to multiprocessing.Pool, with the following
    differences:

    - MapReduce does not require the work function to be picklable.
    - MapReduce adds a reduction step that is guaranteed to run on the master process's
      scope.
    - MapReduce allows the use of critical sections and ordered execution in the work
      function.

    Shared memory segments can be accessed as numpy arrays, allocated via 

    - :py:meth:`sharedmem.empty`,
    - :py:meth:`sharedmem.empty_like`,
    - :py:meth:`sharedmem.copy`,

    Shared memory segments are visible by the master process and worker 
    processes in :py:class:`MapReduce`. Skillful usage of shared memory
    segments can avoid Python pickling as a bottle neck in the scalibility of
    your code.

    Usage
    -----
    The package can be installed via :code:`easy_install sharedmem`.
    Alternatively, the file :code:`sharedmem.py` can be directly embedded into 
    other projects.

    The only external dependency is numpy. sharedmem was designed to
    work with large shared memory chunks via numpy.ndarray.

    Environment variable :code:`OMP_NUM_THREADS` is used to determine the
    default number of workers. On PBS/Torque systems, :code:`PBS_NUM_PPN`
    is used if `OMP_NUM_THREADS is not defined`

    .. attention ::

        This module depends on the `fork` system call, thus is available
        only on posix systems (not Windows).

    Examples
    --------

    Sum up a large array, printing the progress

    >>> input = numpy.arange(1024 * 1024 * 128, dtype='f8')
    >>> output = sharedmem.empty(1024 * 1024 * 128, dtype='f8')
    >>> with sharedmem.MapReduce() as pool:
    >>>    chunksize = 1024 * 1024
    >>>    def work(i):
    >>>        s = slice (i, i + chunksize)
    >>>        output[s] = input[s]
    >>>        return i, sum(input[s]) # we use the slower python sum operator
    >>>    def reduce(i, r):
    >>>        print('chunk', i, 'done')
    >>>        return r
    >>>    r = pool.map(work, range(0, len(input), chunksize), reduce=reduce)
    >>> print numpy.sum(r)
    >>>

    Count the total number of bacon and eggs in a directory.

    >>> files = glob.glob('mydata/*.txt')
    >>> word_count = {'bacon': 0, 'eggs': 0 }
    >>> with sharedmem.MapReduce() as pool:
    >>>    def work(filename):
    >>>        f = file(filename, 'r').read()
    >>>        wc = dict(word_count) # copy the word_count dict
    >>>        for word in f.split():
    >>>            if word in wc:
    >>>                wc[word] += 1
    >>>        return filename, wc
    >>>    def reduce(filename, wc):
    >>>        print (filename, 'done')
    >>>        for key in word_count:
    >>>            word_count[key] += wc[key]
    >>>    pool.map(work, input, reduce=reduce)
    >>> print word_count
    >>>

    pool.ordered can be used to require a block of code to be executed in order
    
    >>> with sharedmem.MapReduce() as pool:
    >>>    def work(i):
    >>>         with pool.ordered:
    >>>            print('Hello World from rank', i, '/', pool.np)
    >>>    pool.map(work, range(pool.np))

    pool.critical can be used to protect a 
    block of code, ensuring no two workers enter the code block at the
    same time.

    >>> counter = sharedmem.empty(1)
    >>> counter[:] = 0
    >>> with sharedmem.MapReduce() as pool:
    >>>    def work(i):
    >>>         with pool.critical:
    >>>             counter[:] += i
    >>>    pool.map(work, range(10))
    >>> print(counter)

    API References
    --------------
    
"""
__author__ = "Yu Feng"
__email__ = "rainwoodman@gmail.com"

__all__ = ['set_debug', 'get_debug', 
        'total_memory', 'cpu_count', 
        'WorkerException', 'StopProcessGroup',
        'background',
        'MapReduce', 'MapReduceByThread',
        'empty', 'empty_like', 
        'full', 'full_like',
        'copy',
        ]

import os
import multiprocessing
import threading
try:
    import Queue as queue
except ImportError:
    import queue

from collections import deque
import traceback
import warnings
import gc
import threading
import heapq
import os
import signal
import time

try:
    import cPickle as pickle
except ImportError:
    import pickle

import numpy
from multiprocessing import RawArray
import ctypes
import mmap
#logger = multiprocessing.log_to_stderr()
#logger.setLevel(multiprocessing.SUBDEBUG)

# sharedmem relies on fork() copy-on-write semantics rather than pickling
# closures/locals to worker processes. Explicitly request the 'fork' context
# on POSIX because macOS (Python 3.8+) defaults to 'spawn' and Linux
# (Python 3.14+) defaults to 'forkserver'.
if os.name == 'posix':
    try:
        _mp = multiprocessing.get_context('fork')
    except ValueError:
        _mp = multiprocessing.get_context()
else:
    _mp = multiprocessing

__shmdebug__ = False

def set_debug(flag):
    """ Set the debug mode.

        In debug mode (flag==True), the MapReduce pool will
        run the work function on the master thread / process.
        This ensures all exceptions can be properly inspected by 
        a debugger, e.g. pdb.

        Parameters
        ----------
        flag : boolean
            True for debug mode, False for production mode.


    """
    global __shmdebug__
    __shmdebug__ = flag

def get_debug():
    """ Get the debug mode.
        
        Returns
        -------
        The debug mode. True if currently in debugging mode.

    """    
    global __shmdebug__
    return __shmdebug__

def total_memory():
    """ Returns the the amount of memory available for use.

        The memory is obtained from MemTotal entry in /proc/meminfo.
        
        Notes
        =====
        This function is not very useful and not very portable. 

    """
    with open('/proc/meminfo', 'r') as f:
        for line in f:
            words = line.split()
            if words and words[0].upper() == 'MEMTOTAL:':
                return int(words[1]) * 1024
    raise IOError('MemTotal unknown')

def cpu_count():
    """ Returns the default number of worker processes to be spawned.

        The default value is the number of physical cpu cores seen by python.
        :code:`OMP_NUM_THREADS` environment variable overrides it.

        On PBS/torque systems if OMP_NUM_THREADS is empty, we try to
        use the value of :code:`PBS_NUM_PPN` variable.

        Notes
        -----
        On some machines the physical number of cores does not equal
        the number of cpus shall be used. PSC Blacklight for example.

    """
    num = os.getenv("OMP_NUM_THREADS")
    if num is None:
        num = os.getenv("PBS_NUM_PPN")
    try:
        return int(num)
    except:
        return multiprocessing.cpu_count()

class LostExceptionType(Warning):
    """ Warning issued when a unpicklable exception occurs.
    """
    pass

class WorkerException(Exception):
    """ Represents an exception that has occured during a worker process 

        Attributes
        ----------
        reason : Exception, or subclass of Exception.
            The underlining reason of the exception.
            If the original exception can be pickled, the type of the exception
            is preserved. Otherwise, a LostExceptionType warning is issued, and
            reason is of type Exception.

        traceback : str
            The string version of the traceback that can be used to inspect the 
            error.

    """
    def __init__(self, reason, traceback):
        if not isinstance(reason, Exception):
            warnings.warn("Type information of Unpicklable exception %s is lost" % reason, LostExceptionType)
            reason = Exception(reason)
        self.reason = reason
        self.traceback = traceback
        Exception.__init__(self, "%s\n%s" % (str(reason), str(traceback)))

class StopProcessGroup(Exception):
    """ A special type of Exception. 
        StopProcessGroup will terminate the worker process/thread 
    """
    def __init__(self):
        Exception.__init__(self, "StopProcessGroup")

class _SharedFlag(object):
    """Lock-free cross-process boolean flag backed by shared memory.

    Unlike multiprocessing.Event, reading or setting a RawValue never acquires
    a POSIX lock, so SIGKILL/SIGTRAP terminating a worker mid-call cannot
    poison the flag for the parent process or sibling workers.
    """
    def __init__(self):
        self._val = _mp.RawValue('b', 0)

    def set(self):
        self._val.value = 1

    def clear(self):
        self._val.value = 0

    def is_set(self):
        return bool(self._val.value)

class ProcessGroup(object):
    """ Monitoring a group of worker processes """
    def __init__(self, backend, main, np, args=(), on_abort=None):
        self.backend = backend
        self.Errors = backend.QueueFactory(1)
        self._tls = backend.StorageFactory()
        self.main = main
        self.args = args
        self._on_abort = on_abort
        self._kill_lock = threading.Lock()
        self.workerguard = threading.Thread(target=self._workerGuard)
        self.errorguard = threading.Thread(target=self._errorGuard)
        # _allDead is waited on only by parent threads; _allDead_flag and
        # _aborted are lock-free shared-memory flags in ProcessBackend so
        # SIGKILL/SIGTRAP can never poison a POSIX Event lock.
        self._allDead = threading.Event()
        if backend is ProcessBackend:
            self._allDead_flag = _SharedFlag()
            self._aborted = _SharedFlag()
            # Per-rank lock-free exit flags serialize normal process teardown
            # (rank 0, 1, ...) without POSIX semaphores or busy-spinning.
            self._exit_turn = _mp.RawArray('b', np)
            if np > 0:
                self._exit_turn[0] = 1
        else:
            self._allDead_flag = self._allDead
            self._aborted = backend.EventFactory()
            self._exit_turn = None
        # each dead child releases one semaphore
        # when all children are dead, _workerGuard sets _allDead event.
        self.semaphore = threading.Semaphore(0)
        self._reaped = [False] * np
        # workers
        self.P = [
            backend.WorkerFactory(target=self._workerMain,
                args=(rank,)) \
                for rank in range(np)
            ]
        # nanny threads
        self.N = [
            threading.Thread(target=self._workerNanny,
                args=(rank, self.P[rank])) \
                for rank in range(np)
            ]
        return

    def abort(self):
        self._aborted.set()
        if self._exit_turn is not None:
            for r in range(len(self._exit_turn)):
                self._exit_turn[r] = 1
        # Only invoke on_abort (e.g. Ordered.abort) in ThreadBackend where locks
        # cannot be poisoned by SIGKILL/SIGTRAP; ProcessBackend uses SIGTRAP.
        if self._on_abort is not None and self.backend is ThreadBackend:
            self._on_abort()

    def post_error(self, e, tb):
        try:
            # Put in the string version of the exception,
            # Some of the Exception types in extension types are probably
            # not picklable (thus can't be sent via a queue),
            # However, we don't use the extra information in customized
            # Exception types anyways.
            try:
                pickle.dumps(e)
            except Exception:
                e = str(e)
            self.Errors.put((e, tb), timeout=0)
        except queue.Full:
            pass
        self.abort()

    def _workerMain(self, rank):
        self._tls.rank = rank
        try:
            self.main(self, *self.args)
        except WorkerException as e:
            raise RuntimeError("worker exception shall never be caught by a worker")
        except StopProcessGroup as e:
            pass
        except BaseException as e:
            self.post_error(e, traceback.format_exc())
        finally:
            # making all workers exit one after another on ProcessBackend:
            # on some Linuxes if many workers (56+) access
            # mmap randomly the termination of the workers
            # run into a deadlock.
            if self._exit_turn is not None:
                while not self._aborted.is_set() and not self._exit_turn[rank]:
                    time.sleep(0.001)

    def killall(self):
        self.abort()
        for rank, p in enumerate(self.P):
            try:
                if isinstance(p, threading.Thread):
                    if p.is_alive():
                        # will die on next self.get() / self.put() / Ordered.__enter__
                        p.join()
                else:
                    # Do NOT call p.is_alive() concurrently with _workerNanny's
                    # process.join(): CPython's Popen.poll()/wait() is not
                    # thread-safe and can leave process.exitcode == None.
                    with self._kill_lock:
                        if self._reaped[rank] or p.pid is None:
                            continue
                        os.kill(p.pid, signal.SIGTRAP)
            except ProcessLookupError:
                continue
            except Exception as e:
                print(e)
                continue

    def _errorGuard(self):
        # this guard will kill every child if
        # an abort is observed. We watch for this every 0.1 seconds
        # (errors do not happen very often)
        # if _allDead is set or killall is emitted, this will end immediately.
        while self.is_alive():
            if self._aborted.is_set():
                self.killall()
                break
            self._allDead.wait(timeout=0.1)

    def _workerNanny(self, rank, process):
        try:
            process.join()
            with self._kill_lock:
                self._reaped[rank] = True
            if not isinstance(process, threading.Thread):
                exitcode = process.exitcode
                if exitcode is not None and exitcode < 0 and exitcode != -signal.SIGTRAP:
                    e = Exception("worker process %d killed by signal %d" % (rank, -
                        exitcode))
                    self.post_error(e, "")
        finally:
            if self._exit_turn is not None and rank + 1 < len(self._exit_turn):
                self._exit_turn[rank + 1] = 1
            self.semaphore.release()

    def _workerGuard(self):
        # this guard will wait till all children are dead.
        for x in self.N:
            self.semaphore.acquire()

        # we then notify the _allDead flag and parent event
        self._allDead_flag.set()
        self._allDead.set()

    def start(self):
        self._allDead.clear()
        self._allDead_flag.clear()
        self._aborted.clear()
        self._reaped = [False] * len(self.P)
        if self._exit_turn is not None:
            for r in range(len(self._exit_turn)):
                self._exit_turn[r] = 1 if r == 0 else 0

        # collect the garbages before forking so that the left-over
        # junk won't throw out assertion errors due to
        # wrong pid in multiprocess.heap
        gc.collect()

        # disable warnings for subprocesses
        # this may workaround some pyzmq deadlocks, but still needs to be tested.
        # c.f. https://github.com/ipython/ipython/issues/6109 

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for x in self.P:
                x.start()

        # p is alive from the moment start returns.
        # thus we can join them immediately after start returns.
        # guardMain will check if the worker has been
        # killed by the os, and simulate an error if so.
        for x in self.N:
            x.start()
        self.errorguard.start()
        self.workerguard.start()

    def get_exception(self):
        # In ProcessBackend, multiprocessing.Queue.put() flushes via a
        # background feeder thread, so give the pipe a bit of slack.
        exp = self.Errors.get(timeout=1)
        return WorkerException(*exp)

    def get(self, Q):
        """ Protected get. Get an item from Q.
            Will block. but if the process group has errors,
            raise an StopProcessGroup exception.

            A worker process will terminate upon StopProcessGroup.
            The master process shall read the error from the process group.

        """
        while not self._aborted.is_set():
            try:
                return Q.get(timeout=0.1)
            except queue.Empty:
                if self._aborted.is_set():
                    raise StopProcessGroup
                # check if the process group is dead
                if not self.is_alive():
                    # graceful shutdown: drain any last item already flushed to Q.
                    try:
                        return Q.get(timeout=0)
                    except queue.Empty:
                        raise StopProcessGroup
                else:
                    continue
        raise StopProcessGroup

    def put(self, Q, item):
        while not self._aborted.is_set():
            try:
                Q.put(item, timeout=0.1)
                return
            except queue.Full:
                if self._aborted.is_set() or not self.is_alive():
                    raise StopProcessGroup
                else:
                    continue
        raise StopProcessGroup

    def is_alive(self):
        return not self._allDead_flag.is_set()

    def is_aborted(self):
        return self._aborted.is_set()

    def join(self, raise_on_error=True):
        self._allDead.wait()
        for x in self.N:
            x.join()

        self.errorguard.join()
        self.workerguard.join()
        if raise_on_error and self._aborted.is_set():
            raise self.get_exception()

class Ordered(object):
    def __init__(self, backend):
        self.backend = backend
        self.cond = backend.ConditionFactory()
        self.counter = _mp.RawValue('l')
        self.tls = backend.StorageFactory()
        self._aborted = None

    def reset(self, aborted=None):
        # Recreate Condition before forking so a previous SIGKILL/SIGTRAP
        # cannot leave a poisoned POSIX lock across MapReduce.map() calls.
        self.cond = self.backend.ConditionFactory()
        self.counter.value = 0
        self._aborted = aborted

    def abort(self):
        with self.cond:
            self.cond.notify_all()

    def move(self, iter):
        self.tls.iter = iter

    def __enter__(self):
        with self.cond:
            while self.counter.value != self.tls.iter:
                if self._aborted is not None and self._aborted.is_set():
                    raise StopProcessGroup
                self.cond.wait(timeout=0.1)
            if self._aborted is not None and self._aborted.is_set():
                raise StopProcessGroup
        return self

    def __exit__(self, *args):
        # increase counter before notifying waiters
        # so that the others waiting will see the new counter
        with self.cond:
            self.counter.value = self.counter.value + 1
            self.cond.notify_all()


class ThreadBackend:
      QueueFactory = staticmethod(queue.Queue)
      EventFactory = staticmethod(threading.Event)
      LockFactory = staticmethod(threading.Lock)
      ConditionFactory = staticmethod(threading.Condition)
      StorageFactory = staticmethod(threading.local)
      @staticmethod
      def WorkerFactory(*args, **kwargs):
        worker = threading.Thread(*args, **kwargs)
        worker.daemon = True
        return worker

class ProcessBackend:
      QueueFactory = staticmethod(_mp.Queue)
      EventFactory = staticmethod(_mp.Event)
      LockFactory = staticmethod(_mp.Lock)
      ConditionFactory = staticmethod(_mp.Condition)

      @staticmethod
      def WorkerFactory(*args, **kwargs):
        if 'fork' not in multiprocessing.get_all_start_methods():
            raise NotImplementedError(
                "ProcessBackend requires the 'fork' start method (POSIX only); "
                "use MapReduceByThread instead."
            )
        worker = _mp.Process(*args, **kwargs)
        worker.daemon = True
        return worker
      @staticmethod
      def StorageFactory():
          return lambda:None

class background(object):
    """ Asyncrhonized function call via a background process.

        Parameters
        ----------
        function : callable
            the function to call
        *args   : positional arguments
        **kwargs : keyward arguments

        Examples
        --------

        >>> def function(*args, **kwargs):
        >>>    pass
        >>> bg = background(function, *args, **kwargs)
        >>> rt = bg.wait()

    """
    def __init__(self, function, *args, **kwargs):
            
        backend = kwargs.pop('backend', ProcessBackend)

        self.result = backend.QueueFactory(1)
        self.worker = backend.WorkerFactory(target=self._closure, 
                args=(function, args, kwargs, self.result))
        self.worker.start()

    def _closure(self, function, args, kwargs, result):
        try:
            rt = function(*args, **kwargs)
        except Exception as e:
            result.put((e, traceback.format_exc()))
        else:
            result.put((None, rt))

    def wait(self):
        """ Wait and join the child process. 
            The return value of the function call is returned.
            If any exception occurred it is wrapped and raised.
        """
        e, r = self.result.get()
        self.worker.join()
        self.worker = None
        self.result = None
        if isinstance(e, Exception):
            raise WorkerException(e, r)
        return r

def MapReduceByThread(np=None):
    """ Creates a MapReduce object but with the Thread backend.

        The process backend is usually preferred.
    """
    return MapReduce(backend=ThreadBackend, np=np)

class MapReduce(object):
    """
        A pool of worker processes for a Map-Reduce operation

        Parameters
        ----------
        backend : ProcessBackend or ThreadBackend
            ProcessBackend is preferred. ThreadBackend can be used in cases where
            processes creation is not allowed.

        np   : int or None
            Number of processes to use. Default (None) is from OMP_NUM_THREADS or
            the number of available cores on the computer. If np is 0, all operations
            are performed on the master process -- no child processes are created.

        Attributes
        ----------
        np   : int
            Number of processes to use. (`omp_get_num_threads()`)

        local : object
            A namespace object that contains variables local to the worker
            thread / process. local is only accessible in the worker processes.

        local.rank : int
            The rank of the current worker. (`omp_get_thread_num()`)

        Notes
        -----
        Always wrap the call to :py:meth:`map` in a context manager ('with') block.

        Examples
        --------

        >>> with sharedmem.MapReduce() as pool:
        >>>     def work(i):
        >>>         return i + pool.local.rank
        >>>     pool.map(work, range(10))
    """
    def __init__(self, backend=ProcessBackend, np=None):
        self.backend = backend
        if np is None:
            self.np = cpu_count()
        else:
            self.np = np

    def _main(self, pg, Q, R, sequence, realfunc):
        # get and put will raise WorkerException
        # and terminate the process.
        # the exception is muted in ProcessGroup,
        # as it will only be dispatched from master.
        self.local = pg._tls
        try:
            while True:
                capsule = pg.get(Q)
                if capsule is None:
                    return
                if len(capsule) == 1:
                    i, = capsule
                    work = sequence[i]
                else:
                    i, work = capsule
                self.ordered.move(i)
                r = realfunc(work)
                pg.put(R, (i, r))
        except BaseException as e:
            if self.backend is ProcessBackend:
                # terminate the join threads of Queues to avoid deadlocks
                Q.cancel_join_thread()
                R.cancel_join_thread()
            raise
        self.local = None

    def __enter__(self):
        self.critical = self.backend.LockFactory()
        self.ordered = Ordered(self.backend)
        self.local = None # will be set during _main
        return self

    def __exit__(self, *args):
        self.ordered = None
        self.local = None
        pass

    def map(self, func, sequence, reduce=None, star=False, minlength=0):
        """ Map-reduce with multile processes.

            Apply func to each item on the sequence, in parallel. 
            As the results are collected, reduce is called on the result.
            The reduced result is returned as a list.
            
            Parameters
            ----------
            func : callable
                The function to call. It must accept the same number of
                arguments as the length of an item in the sequence.

                .. warning::

                    func is not supposed to use exceptions for flow control.
                    In non-debug mode all exceptions will be wrapped into
                    a :py:class:`WorkerException`.

            sequence : list or array_like
                The sequence of arguments to be applied to func.

            reduce : callable, optional
                Apply an reduction operation on the 
                return values of func. If func returns a tuple, they
                are treated as positional arguments of reduce.

            star : boolean
                if True, the items in sequence are treated as positional
                arguments of reduce.

            minlength: integer
                Minimal length of `sequence` to start parallel processing.
                if len(sequence) < minlength, fall back to sequential
                processing. This can be used to avoid the overhead of starting
                the worker processes when there is little work.
                
            Returns
            -------
            results : list
                The list of reduced results from the map operation, in
                the order of the arguments of sequence.
                
            Raises
            ------
            WorkerException
                If any of the worker process encounters
                an exception. Inspect :py:attr:`WorkerException.reason` for the underlying exception.
        
        """ 
        def realreduce(r):
            if reduce:
                if isinstance(r, tuple):
                    return reduce(*r)
                else:
                    return reduce(r)
            return r

        def realfunc(i):
            if star: return func(*i)
            else: return func(i)

        if len(sequence) <= 0 or len(sequence) < minlength or self.np == 0 or get_debug():
            # Do this in serial
            self.local = lambda : None
            self.local.rank = 0

            rt = [realreduce(realfunc(i)) for i in sequence]

            self.local = None
            return rt

        # never use more than len(sequence) processes
        np = min([self.np, len(sequence)])

        Q = self.backend.QueueFactory(64)
        R = self.backend.QueueFactory(64)

        pg = ProcessGroup(main=self._main, np=np,
                backend=self.backend,
                args=(Q, R, sequence, realfunc),
                on_abort=self.ordered.abort)
        self.ordered.reset(aborted=pg._aborted)

        pg.start()

        L = []
        N = []
        def feeder(pg, Q, N):
            j = 0
            try:
                for i, work in enumerate(sequence):
                    if not hasattr(sequence, '__getitem__'):
                        pg.put(Q, (i, work))
                    else:
                        pg.put(Q, (i, ))
                    j = j + 1
                N.append(j)

                for i in range(np):
                    pg.put(Q, None)
            except StopProcessGroup:
                return
            except BaseException as e:
                pg.post_error(e, traceback.format_exc())
                return
            finally:
                pass
        feeder = threading.Thread(None, feeder, args=(pg, Q, N))
        feeder.start()

        # we run fetcher on main thread to catch exceptions
        # raised by reduce 
        count = 0
        try:
            while True:
                try:
                    capsule = pg.get(R)
                except queue.Empty:
                    continue
                except StopProcessGroup:
                    if pg.is_aborted():
                        raise pg.get_exception()
                    # Clean shutdown: all workers exited after receiving None
                    # sentinels and R has been drained.
                    break
                capsule = capsule[0], realreduce(capsule[1])
                heapq.heappush(L, capsule)
                count = count + 1
                if len(N) > 0 and count == N[0]: 
                    # if finished feeding see if all
                    # results have been obtained
                    break
            rt = []
#            R.close()
#            R.join_thread()
            while len(L) > 0:
                rt.append(heapq.heappop(L)[1])
            pg.join()
            feeder.join()
            assert N[0] == len(rt)
            return rt
        except BaseException as e:
            if self.backend is ProcessBackend:
                # terminate the join threads of Queues to avoid deadlocks.
                Q.cancel_join_thread()
                R.cancel_join_thread()
            pg.killall()
            pg.join(raise_on_error=False)
            feeder.join()
            raise


def empty_like(array, dtype=None):
    """ Create a shared memory array from the shape of array.
    """
    array = numpy.asarray(array)
    if dtype is None: 
        dtype = array.dtype
    return anonymousmemmap(array.shape, dtype)

def empty(shape, dtype='f8'):
    """ Create an empty shared memory array.
    """
    return anonymousmemmap(shape, dtype)

def full_like(array, value, dtype=None):
    """ Create a shared memory array with the same shape and type as a given array, filled with `value`.
    """
    shared = empty_like(array, dtype)
    shared[:] = value
    return shared
    
def full(shape, value, dtype='f8'):
    """ Create a shared memory array of given shape and type, filled with `value`.
    """
    shared = empty(shape, dtype)
    shared[:] = value
    return shared

def copy(a):
    """ Copy an array to the shared memory. 

        Notes
        -----
        copy is not always necessary because the private memory is always copy-on-write.

        Use :code:`a = copy(a)` to immediately dereference the old 'a' on private memory
    """
    shared = anonymousmemmap(a.shape, dtype=a.dtype)
    shared[:] = a[:]
    return shared

def fromiter(iter, dtype, count=None):
    return copy(numpy.fromiter(iter, dtype, count))

try:
    # numpy >= 1.16
    _unpickle_ctypes_type = numpy.ctypeslib.as_ctypes_type(numpy.dtype('|u1'))
except:
    # older version numpy < 1.16
    _unpickle_ctypes_type = numpy.ctypeslib._typecodes['|u1']

def __unpickle__(ai, dtype):
    dtype = numpy.dtype(dtype)
    tp = _unpickle_ctypes_type

    # The following lb ub logic replaces ctypeslib.as_ctypes() that does not support
    # strides.
    if ai['strides']:
        lb = 0
        ub = dtype.itemsize
        for s, t in zip(ai['strides'], ai['shape']):
            if t == 0:  # there is no data if any shape is 0.
                lb, ub = 0, 0
                break
            if s < 0:
                lb = lb + (t - 1) * s
            else:
                ub = ub + (t - 1) * s
    else:
        lb = 0
        ub = dtype.itemsize
        for s in ai['shape']:
            ub = ub * s

    # grab a flat char array at the sharemem address, covering the memory region
    # ai refers to.
    ra = (tp * (ub - lb)).from_address(ai['data'][0] + lb)

    # view it as what it should look like. here we assume numpy will not do crazy
    # things like modifying gaps due to striding.
    shm = numpy.ndarray(buffer=ra, dtype=dtype, offset=-lb,
            strides=ai['strides'], shape=ai['shape']).view(type=anonymousmemmap)
    return shm

class anonymousmemmap(numpy.memmap):
    """ Arrays allocated on shared memory. 

        The array is stored in an anonymous memory map that is shared between child-processes.

    """
    def __new__(subtype, shape, dtype=numpy.uint8, order='C'):

        descr = numpy.dtype(dtype)
        _dbytes = descr.itemsize

        shape = numpy.atleast_1d(shape)
        size = 1
        for k in shape:
            size *= k

        bytes = int(size*_dbytes)

        if bytes > 0:
            mm = mmap.mmap(-1, bytes)
        else:
            mm = numpy.empty(0, dtype=descr)
        self = numpy.ndarray.__new__(subtype, shape, dtype=descr, buffer=mm, order=order)
        self._mmap = mm
        return self
        
    def __array_wrap__(self, outarr, context=None, return_scalar=False):
        # after ufunc this won't be on shm!
        return numpy.ndarray.__array_wrap__(self.view(numpy.ndarray), outarr, context, return_scalar)

    def __reduce__(self):
        return __unpickle__, (self.__array_interface__, self.dtype)


