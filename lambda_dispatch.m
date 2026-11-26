% DESPACHO ECONOMICO DE TERMOELETRICAS
% Data: 14/12/2020

clear all; close all; clc;

% =========== DADOS ===============
Pmax = [600, 400, 200]
Pmin = [150, 100, 50]
H =    [510, 7.2,  0.00142;
        310, 7.85, 0.00194;
        78,  7.97, 0.0048]
C =    [0.9, 1, 1]

Pl = 850;
n = 3;

% ========== CALCULOS =============

%------ Limites e Restricoes da Otimizacao ----------
% Atribuicao das variaveis do problema as variaveis de da otimizacao.
% Caso seja necessario tratar dados, fazer aqui.

% Aeq e Beq fornecem restricoes para as variaveis do problema
% tal que Aeq*x = Beq, neste caso as variaveis P entao x = P. Logo,

Aeq = ones(1,n)       % Representa quais variaveis e com que peso devem ser soma-
                      % dos no lado esquerdo da restricao. So temos uma
                      % restricao, portanto eh um vetor apenas, se houvessem
                      % mais seria uma matriz


Beq = Pl              % Representa quais valores a soma das variaveis confor-
                      % me define Aeq, ou seja, o lado direito das equacoes de
                      % restricao. Como estamos utilizando apenas uma restricao,
                      % eh um unico valor, se houvessem mais seria um vetor.

% Se houvesse restricoes dadas por inequacoes, se utilizariam os parametros
% A e B da funcao fmincon, mas neste caso nao tem, entao foram passados ve-
% tores vazios para estes parametros (observe na chamada do fmincon abaixo)

ub = Pmax             % "Upper boundary": limites maximos de geracao
lb = Pmin             % "Lower boundary": limites minimos de geracao

%------ Criacao da funcao objetivo ----------
C = [C;C;C]           % Em algumas versoes mais antigas do MATLAB precisa
                      % reestruturar C, desta maneira para fazer a
                      % multiplicacao "element wise"

F = @(P) sum(sum(H'.*C.*[ones(1,n); P; P.^2]))  % Funcao de custo a ser minimizada, aproveitando
                                                % estrutura vetorial/matricial.
                                                % As incognitas sao (1,P,P^2) e os coeficientes
                                                % multiplicativos sao H'.*C
                                                % Somando todos elementos da matriz nas duas
                                                % direcoes se obtem o custo total.

%------ Otimizacao ----------
X0 = Pl/n * ones(1,n)   % Inicializacao

options = optimoptions('fmincon','Display','iter','Algorithm','sqp');
[x,fval,exitflag,output,lambda,grad,hessian] = fmincon(F, X0, [], [], Aeq, Beq, lb, ub,[],options)

% ====== OUTPUTS DO PROGRAMA ========
% Nao atribui diretamente para estas variaveis para ficar
% mais claro o codigo e facil de adaptar as saidas se desejar mudar
% a estrutura, por exemplo, para outra aplicacao.

P = x                            % Vetor com as potencias das unidades geradoras
custo_incremental = grad'
custo_marginal = -lambda.eqlin
custo_total = fval
