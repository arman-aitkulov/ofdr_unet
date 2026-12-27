try:
    import cupy as cp
except ImportError: # no GPU: fall back to NumPy
    import numpy as cp
    cp.asnumpy = cp.asarray
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import butter, lfilter
from scipy.interpolate import interp1d

# generating backscattered signal:
def prodB(ck,zk,beta1,beta0,phiDiff1,phiDiff2,A,alpha):
    B = 0
    doubleBeta = 2*beta1
    halfDiff2 = 0.5*phiDiff2
    for z, c in zip(zk, ck):
        tau = doubleBeta*z #delay
        #difference between the delayed phi and the original phi
        phi_delta = tau*(-phiDiff1 + tau*halfDiff2)
        B = B + c*cp.exp(1j*(-2*beta0*z + phi_delta))*A
    return B

# driving signal:
def gaussian(x, mu, sig):
    return cp.exp(-cp.power(x - mu, 2.) / (2 * cp.power(sig, 2.)))


# generating non-linearity:
def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a


def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = lfilter(b, a, data)
    return y

def non_linearity_gen(M):
    dt = 1
    N = 100
    T = dt * N
    band = 1 / T
    npoints = 100 * T

    fs = 1/dt
    noise = np.random.normal(0, .1, npoints)
    #tNoise = peg.utils.time_axis(npoints, fs=fs)

    f1 = 1 / T
    f2 = f1 + band

    noiseFilt = butter_bandpass_filter(noise, f1, f2, fs, order = 5)
    I = np.random.randint(1, npoints - T - 1)
    gamma = noiseFilt[I:I+N]
    
    x = np.linspace(0, 10, N)
    x_new = np.linspace(0, 10, M)
    resample = interp1d(x, gamma, kind='cubic')
    gamma_rs = resample(x_new)
    
    return gamma_rs


# delaying the instance of the Signal class:
def fftDelay(x,delayedSamples,M):
    x = np.reshape(x, (M,))
    fftX = np.fft.fft(x)
    pnts = np.linspace(0, M-1, M)
    shiftFunction = np.exp((-2j*np.pi*delayedSamples*pnts)/(M))
    shiftFunction = np.exp(((-2*np.pi*1j*pnts*delayedSamples)/(M)) + (delayedSamples*np.pi*1j))
    shiftFunction = np.fft.fftshift(shiftFunction)
    fftXdelayed = np.multiply(fftX,shiftFunction)
    xDelayed = np.fft.ifft(fftXdelayed)
    
    if delayedSamples >= 0:
        xDelayed[0:int(delayedSamples)] = 0
    else:
        xDelayed[M-int(abs(delayedSamples)):M] = 0
    
    return xDelayed

# instantaneous carrier phase variation: phi(t) = 2*pi * integral_0^t delta_nu
def phase_from_dnu(delta_nu, t):
    return cumulative_trapezoid(2*np.pi*delta_nu, t, initial=0)

def signalDelay(iq, delta_nu, delay, fs):
    delayedSamples = delay*fs
    M = max(iq.shape)
    
    iq_delayed = fftDelay(iq, delayedSamples,M)
    delta_nu_delayed = fftDelay(delta_nu, delayedSamples,M)
    
    return iq_delayed.real, delta_nu_delayed.real
