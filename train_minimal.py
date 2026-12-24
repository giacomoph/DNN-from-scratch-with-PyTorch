import torch #gestione dei tensori e calcolo automatico dei gradienti
import torch.nn as nn #selezione del modulo neural network
# nn contiene layers, loss functions, activation functions, etc.


#Creazione di un dataset sintetico per il training 
#Tensore 2D con 200 (righe) campioni/eventi e 6 (colonne) features/variabili cinematiche in HEP
#Distribuzione casuale dei dati, gaussiana con media 0 e deviazione standard 1 (valori anche negativi)
X = torch.randn(200, 6)  # 200 samples, 6 features




#estraggo in [0, 2) quindi 0 fondo o 1 segnale, e lo trasformo in float
#(200 righe, 1 colonna) perchè voglio avere un tensore colonna in output
#.float percè la loss function che userò (BCELoss) richiede float come target
y = torch.randint(0, 2, (200, 1)).float() 


#DEFINIZIONE DELLA RETE NEURALE
#ogni rete neurale in PyTorch è una sottoclasse di nn.Module
#nn.Module traccia automaticamente tutti i parametri della rete (weights e bias) e permette di fare il forward pass e il backward pass

class MyDNN(nn.Module):
    def __init__(self, input_dim): #input_dim = numero di features in ingresso
        super(MyDNN, self).__init__() #inizializzo la classe base nn.Module (obbligatorio)
        #inizio ad attaccare i pezzi alla rete, definendo i layers così nel forward me lo ritrovo già pronto
        
        #nn.Linear(6, 16) crea scatola che prende 6 numeri in 16 nuovi calcolando 16 combili diverse dei 6 input, con pesi e bias da imparare durante il training
        self.fc1 = nn.Linear(input_dim, 16) #parte da input_dim input (qui 6) e produce 16 output (attivazioni intermedie)
        self.fc2 = nn.Linear(16, 8) #prende 16 input e produce 8 output (attivazioni intermedie)
        self.fc3 = nn.Linear(8, 1) #prende 8 input e produce 1 output (logit) --> verdetto finale per quell'evento (0 o 1)
        #regola: numero di uscita di un layer deve essere uguale al numero di ingresso di quello dopo
        self.sigmoid = nn.Sigmoid() #prende il numero in output da fc3 e lo trasforma in un numero tra 0 e 1 (probabilità)
        #se esce numero molto negativo diventa 0, se esce 0 diventa 0.5, se esce numero molto positivo diventa 1



#In questa fase definisco come i dati passano attraverso la rete (forward pass)
    def forward(self, x): #prende i 200 eventi con 6 variabili ciascuno
        x = torch.relu(self.fc1(x)) #Fa passare x nel primo layer (fc1: da 6 numeri a 16), poi applica relu (azzera tutti i valori negativi) e sovrascrive la variabile x con questo risultato intermedio (ora ha forma (200, 16)).
        x = torch.relu(self.fc2(x)) #Prende la nuova x (16 numeri), la fa passare nel secondo layer (fc2: da 16 a 8), applica di nuovo relu e aggiorna x (ora ha forma (200, 8)).
        x = self.sigmoid(self.fc3(x)) #Prende la x (8 numeri), la fa passare nell'ultimo layer (fc3: da 8 a 1 numero solo) e applica la sigmoid per schiacciare quel numero tra 0 e 1 (una probabilità). Ora x ha forma (200, 1).
        return x #restituisce il verdetti finale per tutti i 200 eventi 


# 3. Istanzia la rete e fai una prova "a vuoto" (un forward pass)
model = MyDNN(input_dim=6) #crea la rete e alloca i tensori dei pesi e bias (random inizializzati) per tutti i layers definiti sopra
output = model(X) #prendi i dati X, li moltiplica per i pesi e bias della rete e restituisce le probabilità (la sigmoid è già dentro forward) in output
#model è la rete neurale, X sono i dati di input, output è il risultato del forward pass della rete sui dati X



print("Shape input: ", X.shape) #print della forma del tensore di input (200, 6) just for checking
print("Shape output:", output.shape) #print della forma del tensore di output (200, 1) ossia la predizione della rete per tutti i 200 eventi
#Controllo importante: la forma dell'output deve essere (200, 1) perchè voglio avere un verdetto per ogni evento (0 o 1) altrimenti c'è un errore nella definizione della rete (numero di neuroni in uscita dell'ultimo layer deve essere 1)
print("Primi 5 probabilità:", output[:5].detach().squeeze()) #prende 5 predizioni della rete, le stacca dal grafo dei gradienti (detach) e le schiaccia in un tensore 1D (squeeze) per stampare solo i valori senza dimensioni extra