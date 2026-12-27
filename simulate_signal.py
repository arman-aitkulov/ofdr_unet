try:
    import cupy as cp
except ImportError: # no GPU: fall back to NumPy
    import numpy as cp
    cp.asnumpy = cp.asarray
import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import nu2lambda
import time
from all_functions import*
from scipy.signal.windows import tukey
import scipy.interpolate
from scipy import signal
import pickle
from numpy.random import randint
import sys
import os

tic = time.perf_counter()

L1 = 5 #length of the 1st fiber link
L2 = 5
L = L1 + L2

band = 1.25*(10**12) #swept band
T = 0.1
sigma = band/T #swept rate


neff = 1.5 #effective refractive index
c0 = 3*(10**8)

fb = (2*L*neff*sigma)/c0 #maximum beat frequency
fs = 2*fb #sampling frequency

npoints = int(4*L*neff*band/c0) #required number of time points
t_np = np.arange(npoints) * (1/fs) #time axis (numpy)
t = cp.array(t_np) #time axis (cupy)

spacing = 250 #250 corresponds to a sampling of 2 cm, approximately

#generating perturbation
out_dir = sys.argv[1] if len(sys.argv) > 1 else 'simulated_data/train' #output folder
os.makedirs(out_dir, exist_ok=True)
filename = os.path.join(out_dir, 'data')
nfps = randint(1, 4) #number of perturbation tones (1 to 3)
fps = randint(0, 100, nfps) #perturbation frequencies
fps = np.sort(fps)

#fps = [300]

amps = np.arange(0.01,0.95,0.01)
amps = amps[np.random.choice(len(amps), size=nfps, replace=False)]
#amps = [0.3]

theta = 0*t
for ii in range(len(fps)):
    theta = theta + amps[ii]*cp.sin(2*cp.pi*fps[ii]*t)
    filename = filename + '_' + str(fps[ii]) + '_' + str(round(amps[ii], 2))
filename = filename + '.p'

theta_np = cp.asnumpy(theta)

theta_angle = np.angle(np.exp(2j*theta_np))
theta_error = theta_angle - np.unwrap(theta_angle)
comparison = theta_error == np.zeros(npoints)
equal_arrays = comparison.all()

if equal_arrays == False:
    sys.exit('Perturbation phase wraps, signal discarded')


#parameters of the driving signal:
FWHM = 100 #full width at half maximum
C = FWHM / 2.35482
mu = 0
A = gaussian(t, mu, C) #driving signal

#generating instantaneous carrier frequency variation
nu0 = 210*(10**12)
lambda0 = nu2lambda(nu0)
nu1 = int(-band/2)
nu2 = int(band/2)
delta_nu = cp.linspace(nu1, nu2, npoints)

phi_np = phase_from_dnu(cp.asnumpy(delta_nu), t_np) #instantaneous carrier phase variation
phi_diff1 = cp.array(np.gradient(phi_np)/np.gradient(t_np)) #1st derivative of phi
phi_diff2 = cp.array(np.gradient(np.gradient(phi_np))/np.gradient(t_np)) #2nd derivative of phi

N1 = int((L1*neff*band)/(0.6*c0)) #number of scattering centers
beta0 = 2*cp.pi*neff/lambda0
beta1 = neff/c0

alpha_dB = 0.0002
alpha = alpha_dB/4.342944819

#generating backscattered signal
ck = cp.random.rayleigh(1, N1) #Rayleigh coefficients
zk = cp.random.uniform(0, L1, N1) #Scatterers
zk = cp.sort(zk)
b0 = prodB(ck,zk,beta1,beta0,phi_diff1,phi_diff2,A,alpha)


#generating backscattered signal of the 2nd fiber link
tau = beta1*L1 #delay due to the 1st fiber link


A_del, delta_nu_del = signalDelay(cp.asnumpy(A), cp.asnumpy(delta_nu), tau, fs) #delayed driving signal and frequency variation
theta_diff = cp.array(np.gradient(theta_np)/np.gradient(t_np))
theta_del = theta - tau * theta_diff #perturbation signal delayed by tau

theta0_del = cp.zeros(npoints)

phi_np_del = phase_from_dnu(delta_nu_del, t_np)
phi_diff1_del = cp.array(np.gradient(phi_np_del)/np.gradient(t_np))
phi_diff2_del = cp.array(np.gradient(np.gradient(phi_np_del))/np.gradient(t_np))

A_del = cp.array(A_del)
N2 = int((L2*neff*band)/(0.6*c0)) #number of scattering centers
ck2 = cp.random.rayleigh(1, N2) #Rayleigh coefficients
zk2 = cp.random.uniform(L1, L, N2) #Scatterers
zk2 = cp.sort(zk2)
b0_del = prodB(ck2,zk2,beta1,beta0,phi_diff1_del,phi_diff2_del,A_del,alpha)
beta0_term = 2*beta0*L1
b1_pert = cp.exp(2j*(theta_del - beta0_term))*b0_del

b1 = cp.exp(2j*(theta0_del - beta0_term))*b0_del

b_tot = b0 + b1
b_tot_pert = b0 + b1_pert

# Pr = cp.mean(abs(b_tot)**2)
# SNR_dB = 20

# noise_dev = cp.sqrt(Pr/(2*10**(SNR_dB/20)))
# noise = cp.random.normal(0,noise_dev,npoints)+1j*cp.random.normal(0,noise_dev,npoints)
# noise_pert = cp.random.normal(0,noise_dev,npoints)+1j*cp.random.normal(0,noise_dev,npoints)

# b_tot = b_tot + noise
# b_tot_pert = b_tot_pert + noise_pert

toc = time.perf_counter()

print(f"{toc - tic:0.4f} seconds")

b_tot = cp.asnumpy(b_tot)
b_tot_pert = cp.asnumpy(b_tot_pert)

#plotting in spatial domain
B_plot = np.fft.fft(b_tot.real)/npoints
B_plot = B_plot[range(int(npoints/2))]
values = np.arange(int(npoints/2))
time_period  = npoints/fs
frequencies = values/time_period
z_converted = frequencies*c0/(2*sigma*neff)
plt.figure(1)
plt.plot(z_converted,B_plot.real)
plt.xlabel('Length [m]')

B_plot_pert= np.fft.fft(b_tot_pert.real)/npoints
B_plot_pert = B_plot_pert[range(int(npoints/2))]
plt.figure(2)
plt.plot(z_converted,B_plot_pert.real)
plt.xlabel('Length [m]')

B = np.fft.fft(b_tot)/npoints
B_pert = np.fft.fft(b_tot_pert)/npoints

# extracting perturbations at different positions
z_sampled = z_converted[0:-1:spacing]
Lz = len(z_sampled) #number of elements on the newly sampled z-axis
fp_sample = np.arange(spacing)/time_period
pert_sample = np.zeros((Lz,spacing))

b_samples = np.empty((Lz,2*spacing),dtype = np.complex128)
b_pert_samples = np.empty((Lz,2*spacing),dtype = np.complex128)
ratio_std_samples = np.empty((Lz,2*spacing),dtype = np.complex128)
wnumber = int(npoints/spacing)

B = np.concatenate((B,np.zeros(int(0.5*spacing))),axis=0)
B_pert = np.concatenate((B_pert,np.zeros(int(0.5*spacing))),axis=0)

ratio_ideal_samples = np.empty((Lz,2*spacing),dtype = np.complex128)
ratio_theta_sample =  np.exp(2j*signal.resample(theta_np, 2*spacing))
ratio_rest_sample = np.exp(2j*np.zeros(2*spacing))

for i, zCurrent in enumerate(z_sampled):
    if i<Lz/2:
        ratio_ideal_samples[i,:] = ratio_rest_sample
        angle_ideal = np.angle(ratio_rest_sample)
    else:
        ratio_ideal_samples[i,:] = ratio_theta_sample
        angle_ideal = np.angle(ratio_theta_sample)
        
    lwr_bound = npoints - (i+1)*spacing
    upr_bound = npoints - i*spacing
    W = np.zeros(npoints+int(0.5*spacing))
    W[lwr_bound:upr_bound] = tukey(upr_bound-lwr_bound,0.2)
    B_sample = B*W
    B_pert_sample = B_pert*W
    
    B_sample_padded = B_sample[-int(0.5*spacing)+lwr_bound:upr_bound+int(0.5*spacing)]
    B_pert_sample_padded = B_pert_sample[-int(0.5*spacing)+lwr_bound:upr_bound+int(0.5*spacing)]
    
    b_samples[i,:] = 2*spacing*np.fft.ifft(B_sample_padded)
    b_pert_samples[i,:] = 2*spacing*np.fft.ifft(B_pert_sample_padded)
    ratio_std_samples[i,:] = b_pert_samples[i,:]/b_samples[i,:]
    
    angle_sample = np.angle(ratio_std_samples[i,:])
    ANGLE_sample = abs(np.fft.fft(angle_sample)/len(angle_sample))
    ANGLE_sample = ANGLE_sample[range(int(len(ANGLE_sample)/2))]
    pert_sample[i,:] = ANGLE_sample#/fp_sample[i]


# plotting the 2d colormap
x = z_sampled
y = fp_sample
z = pert_sample
z[z == np.inf] = 0

plt.figure(3)
plt.imshow(np.transpose(pert_sample),origin='lower',aspect='auto',extent=[x.min(), x.max(), y.min(), y.max()])
cbar = plt.colorbar()
plt.xlabel('Length [m]')
plt.ylabel('Perturbation frequency [Hz]')
cbar.ax.set_ylabel('rad/Hz', rotation=270)
cbar.ax.set_ylabel('rad/Hz', rotation=270)


#saving to a file
file = open(filename, 'wb')
pickle.dump(b_samples, file)
pickle.dump(b_pert_samples, file)
pickle.dump(ratio_ideal_samples, file)
pickle.dump(ratio_std_samples, file)
file.close()
print('saved', filename)

# t_small = np.arange(spacing) * (1/(spacing*10))
# theta_small = signal.resample(theta_np, spacing)
# fig, axs = plt.subplots(3, 2)
# axs[0, 0].plot(t_small, theta_small)
# axs[0, 0].set_title('Perturbation')
# axs[0, 0].set(ylabel='Amplitude')
# freq_small = np.fft.fftfreq(spacing,d=1/(spacing*10))
# fftTheta_small = np.fft.fft(theta_small)/len(theta_small)
# axs[0, 1].plot(freq_small,abs(fftTheta_small))
# axs[0, 1].set_title('FFT of perturbation')
# axs[0, 1].set_xlim([-3000, 3000])
# theta_exp_small = np.exp(2j*theta_small)
# expfft_small = np.fft.fft(theta_exp_small)/len(theta_small)
# axs[1, 0].plot(t_small, np.real(theta_exp_small))
# axs[1, 0].set_title('Exp(-2j*perturbation), real part')
# axs[1, 0].set(ylabel='Amplitude')
# axs[1, 1].plot(freq_small,np.real(expfft_small))
# axs[1, 1].set_title('FFT of exp(-2j*perturbation), real part')
# axs[1, 1].set_xlim([-3000, 3000])
# axs[2, 0].plot(t_small, np.imag(theta_exp_small))
# axs[2, 0].set_title('Exp(-2j*perturbation), imaginary part')
# axs[2, 1].plot(freq_small,np.imag(expfft_small))
# axs[2, 1].set_title('FFT of exp(-2j*perturbation), imaginary part')
# axs[2, 0].set(xlabel='Time [s]', ylabel='Amplitude')
# axs[2, 1].set(xlabel='Frequency [Hz]')
# axs[2, 1].set_xlim([-3000, 3000])


